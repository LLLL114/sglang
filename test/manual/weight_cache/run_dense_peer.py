# SPDX-License-Identifier: Apache-2.0
"""Eight-GPU acceptance matrix. Use --model for Qwen3 BF16 and --large for 8B."""

import argparse
import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import psutil


def layout_args(layout):
    tp, pp = map(int, layout)
    return [
        "--tp-size",
        str(tp),
        "--pp-size",
        str(pp),
        "--dtype",
        "bfloat16",
        "--attention-backend",
        "triton",
        "--weight-cache-transport",
        "torch_ipc",
    ]


def devices(layout, base):
    tp, pp = map(int, layout)
    return list(range(base, base + tp * pp))


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def live_group_pids(pgid):
    pids = []
    for process in psutil.process_iter(["pid", "status"]):
        try:
            if (
                process.info["status"] != psutil.STATUS_ZOMBIE
                and os.getpgid(process.pid) == pgid
            ):
                pids.append(process.pid)
        except ProcessLookupError:
            pass
    return pids


def stop(process):
    if process is None:
        return
    # A launcher can exit before its workers. Reap it and wait for the whole
    # process group, escalating only this test's group if workers do not exit.
    if process.poll() is None:
        # Let the launcher stop and join its own workers before escalating.
        process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            pass
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + 15
        while True:
            process.poll()
            remaining = live_group_pids(process.pid)
            if not remaining:
                process.wait(timeout=15)
                return
            if time.monotonic() >= deadline:
                break
            time.sleep(0.2)
    raise TimeoutError(f"test workers did not exit: {remaining}")


def start(command, gpus, path, env):
    env = dict(env, CUDA_VISIBLE_DEVICES=",".join(map(str, gpus)))
    with path.open("w") as log:
        print("START", path.name, " ".join(command), flush=True)
        return subprocess.Popen(
            command,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )


def wait_ready(process, uuids, env, timeout):
    from sglang.srt.weight_cache.utils import _read_ready_pid

    paths = [
        Path(env["SGLANG_WEIGHT_CACHE_READY_TEMPLATE"].format(device_uuid=u))
        for u in uuids
    ]
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"daemon exited with status {process.returncode}; inspect its log"
            )
        try:
            pids = [_read_ready_pid(str(p)) for p in paths]
            if all(pid is not None and os.getpgid(pid) == process.pid for pid in pids):
                return
        except (OSError, ValueError):
            pass
        time.sleep(1)
    raise TimeoutError("daemon readiness timed out")


def generate(model, layout, gpus, directory, env, timeout, token=None):
    port = free_port()
    command = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        model,
        *layout_args(layout),
        *(["--weight-cache-peer-from", token] if token else []),
        "--weight-cache-mode",
        "client",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--mem-fraction-static",
        "0.82",
        "--context-length",
        "512",
        "--max-running-requests",
        "2",
        "--max-total-tokens",
        "1024",
        "--cuda-graph-backend-decode",
        "disabled",
        "--cuda-graph-backend-prefill",
        "disabled",
    ]
    process = start(command, gpus, directory, env)
    try:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(
                    f"engine exited with status {process.returncode}: {directory}"
                )
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/health", timeout=2
                ) as response:
                    if response.status == 200:
                        break
            except (urllib.error.URLError, TimeoutError):
                time.sleep(1)
        else:
            raise TimeoutError(f"engine readiness timed out: {directory}")
        responses = []
        for prompt in ("The capital of France is", "Write the next number: 1, 2, 3,"):
            body = json.dumps(
                {
                    "text": prompt,
                    "sampling_params": {"temperature": 0, "max_new_tokens": 16},
                    "return_logprob": True,
                    "logprob_start_len": 0,
                }
            ).encode()
            request = urllib.request.Request(
                f"http://127.0.0.1:{port}/generate",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=timeout) as response:
                responses.append(json.load(response))
        return responses
    finally:
        stop(process)


def fetch(gpu):
    from sglang.srt.platforms import current_platform
    from sglang.srt.weight_cache.protocol import (
        PROTOCOL_VERSION,
        get_socket_path,
        handshake_with_daemon,
        recv_msg,
        send_msg,
    )
    from sglang.srt.weight_cache.transport import get_client_transport_backend

    uuid = current_platform.get_device_uuid(gpu)

    def request(data, expected=None):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(60)
            sock.connect(get_socket_path(uuid))
            handshake_with_daemon(sock, expected_publication=expected)
            send_msg(sock, data)
            result = recv_msg(sock)
            assert result["status"] == "ok"
            return result

    meta = request({"type": "query_config"})
    state = request(
        {
            "type": "fetch_state",
            "config": meta["config"],
            "protocol_version": PROTOCOL_VERSION,
        },
        meta["publication_id"],
    )
    backend = get_client_transport_backend(state["transport_backend"])
    return {
        name: backend.import_tensor(entry) for name, entry in state["entries"].items()
    }


def digest(gpu):
    import torch

    def checksum(tensor):
        return hashlib.sha256(memoryview(tensor.numpy())).hexdigest()

    with torch.cuda.device(gpu), ThreadPoolExecutor(4) as pool:
        tensors = fetch(gpu)
        result = {}
        aliases = {}
        for key, t in sorted(tensors.items()):
            first = aliases.setdefault(t.data_ptr(), key)
            data = t.detach().contiguous().view(torch.uint8).flatten().cpu()
            result[key] = [
                list(t.shape),
                str(t.dtype),
                first,
                pool.submit(checksum, data),
            ]
        for entry in result.values():
            entry[-1] = entry[-1].result()
    return result


@contextmanager
def group(model, layout, gpus, log, env, timeout, token=None, *, enable_reshard=False):
    from sglang.srt.platforms import current_platform

    uuids = [current_platform.get_device_uuid(gpu) for gpu in gpus]
    command = [
        sys.executable,
        "-m",
        "sglang.srt.weight_cache.daemon",
        "--model-path",
        str(model),
        *layout_args(layout),
        "--timeout",
        str(timeout),
        "--weight-cache-timeout",
        str(timeout),
    ]
    if token:
        command += ["--weight-cache-peer-from", token]
    else:
        port = free_port()
        command += [
            "--weight-cache-peer-source",
            "--engine-info-bootstrap-port",
            str(port),
        ]
        if enable_reshard:
            command.append("--weight-cache-enable-reshard")
    proc = start(command, gpus, log, env)
    try:
        wait_ready(proc, uuids, env, timeout)
        yield token or f"http://127.0.0.1:{port}"
    finally:
        stop(proc)


def run(args):
    import pynvml
    import torch

    pynvml.nvmlInit()
    assert torch.cuda.device_count() >= 8
    for i in range(8):
        assert not pynvml.nvmlDeviceGetComputeRunningProcesses(
            pynvml.nvmlDeviceGetHandleByIndex(i)
        )
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix="wr-") as tmp:
        os.environ.update(
            SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE=tmp + "/{device_uuid}.sock",
            SGLANG_WEIGHT_CACHE_READY_TEMPLATE=tmp + "/{device_uuid}.ready",
        )
        env = dict(os.environ, NCCL_IB_DISABLE="1", PYTHONUNBUFFERED="1")
        local = Path(tmp) / "config-only"
        local.mkdir()
        for name in [
            "config.json",
            "tokenizer_config.json",
            "tokenizer.json",
            "generation_config.json",
            "merges.txt",
            "vocab.json",
        ]:
            if (args.model / name).is_file():
                shutil.copyfile(args.model / name, local / name)
        cases = {"11": ["11", "21"], "21": ["21", "11", "41"], "41": ["21"]}
        if args.large:
            cases["41"].append("22")
            cases["22"] = ["41"]
        else:
            cases["11"].append("12")
            cases["12"] = ["12", "11"]
        smoke = "21" if args.large else "12"

        def run_group(layout, source=None, token=None):
            native = source is None
            label = "native-" + layout if native else source + "-" + layout
            gpus = devices(layout, 0 if native else 4)
            model = args.model if native else local
            with group(
                model,
                layout,
                gpus,
                out / (label + ".log"),
                env,
                args.timeout,
                token,
                enable_reshard=native,
            ) as ref:
                for rank, gpu in enumerate(gpus):
                    stats = digest(gpu)
                    (out / f"{label}-{rank}.json").write_text(json.dumps(stats))
                print("HASHED", label, flush=True)
                if layout == smoke and (native or source == "11") and not args.no_smoke:
                    reply = generate(
                        str(model),
                        layout,
                        gpus,
                        out / (label + "-engine.log"),
                        env,
                        args.timeout,
                        token,
                    )
                    (out / (label + "-generation.json")).write_text(json.dumps(reply))
                if native:
                    for dst in cases[layout]:
                        run_group(dst, layout, ref)

        for src in cases:
            run_group(src)
        assert not list(local.glob("*.safetensors*"))
        compare(out, cases)
        if not args.no_smoke:
            responses = [
                json.loads((out / f"{prefix}-{smoke}-generation.json").read_text())
                for prefix in ("native", "11")
            ]
            for a, b in zip(*responses, strict=True):
                left, right = (v["meta_info"]["output_token_logprobs"] for v in (a, b))
                assert [v[1] for v in left] == [v[1] for v in right]
                torch.testing.assert_close(
                    torch.tensor([v[0] for v in left]),
                    torch.tensor([v[0] for v in right]),
                    atol=1e-3,
                    rtol=1e-3,
                )
            print("PASS IPC", smoke)


def compare(out, cases):
    for src, targets in cases.items():
        for dst in targets:
            count = 0
            for rank in devices(dst, 0):
                ref, actual = [
                    json.loads((out / f"{prefix}-{dst}-{rank}.json").read_text())
                    for prefix in ("native", src)
                ]
                bad = [k for k in set(ref) | set(actual) if ref.get(k) != actual.get(k)]
                assert not bad, (src, dst, rank, bad[:5])
                count += len(ref)
            print("PASS", src, dst, count, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--large", action="store_true")
    parser.add_argument("--no-smoke", action="store_true")
    parser.add_argument("--timeout", type=int, default=360)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
