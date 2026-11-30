"""用 Chrome DevTools Protocol 截取前端真实渲染结果。

headless --screenshot 的 virtual-time-budget 会冻结真实时间，
SSE 长连接因此永远停在首字。这里用 CDP 真实等待。
"""
from __future__ import annotations

import asyncio
import base64
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
PORT = 9222


async def capture(url: str, out: Path, wait_seconds: float = 22, width: int = 1440, height: int = 1300):
    import websockets

    profile = Path(r"C:\Users\33519\AppData\Local\Temp\lm-chrome-profile")
    proc = subprocess.Popen(
        [
            CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars",
            f"--remote-debugging-port={PORT}", f"--user-data-dir={profile}",
            f"--window-size={width},{height}", "about:blank",
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        # 等 DevTools 端点就绪
        ws_url = None
        for _ in range(60):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json/version", timeout=2) as r:
                    ws_url = json.load(r)["webSocketDebuggerUrl"]
                break
            except Exception:  # noqa: BLE001
                time.sleep(0.5)
        if not ws_url:
            raise RuntimeError("DevTools 端点未就绪")

        async with websockets.connect(ws_url, max_size=64 * 1024 * 1024) as ws:
            msg_id = 0

            async def send(method: str, params: dict | None = None, target: str | None = None) -> dict:
                nonlocal msg_id
                msg_id += 1
                payload = {"id": msg_id, "method": method, "params": params or {}}
                if target:
                    payload["sessionId"] = target
                await ws.send(json.dumps(payload))
                while True:
                    data = json.loads(await ws.recv())
                    if data.get("id") == msg_id:
                        return data.get("result", {})

            # 建新 target
            target = (await send("Target.createTarget", {"url": "about:blank"}))["targetId"]
            session = (await send("Target.attachToTarget", {"targetId": target, "flatten": True}))["sessionId"]

            await send("Page.enable", target=session)
            await send("Emulation.setDeviceMetricsOverride",
                       {"width": width, "height": height, "deviceScaleFactor": 1, "mobile": False},
                       target=session)
            await send("Page.navigate", {"url": url}, target=session)

            await asyncio.sleep(wait_seconds)

            shot = await send("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": True},
                              target=session)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(base64.b64decode(shot["data"]))
            print(f"saved {out} ({out.stat().st_size} bytes)")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    url_arg = sys.argv[1]
    out_arg = Path(sys.argv[2])
    wait = float(sys.argv[3]) if len(sys.argv) > 3 else 22
    asyncio.run(capture(url_arg, out_arg, wait))
