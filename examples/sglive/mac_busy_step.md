# 真 Mac 步骤：页面卡住时会不会点到别的行

**想知道什么**：点击前上方多出一行、页面同时卡住时，SGLive 会不会按到移过来的那一行。
在 Windows 的无界面 Chrome 上，main 是 10 次错 10 次。真 Mac 上还没有人见过。

## 准备

1. 把下面的内容存成 `busy.html`，用 Chrome 打开。页面每 4 秒在最上面加一行，然后卡住 1.5 秒；点到哪一行会写在页面顶部，也会写进控制台。

```html
<!doctype html><meta charset="utf-8"><title>Busy list</title>
<style>body{margin:0;font:16px Arial}#log{height:60px;padding:8px;background:#eee}a{display:block;height:48px;line-height:48px;padding:0 12px;border-bottom:1px solid #ddd}</style>
<div id="log">No click yet</div>
<div id="list"><a href="#1">Greta Vesper</a><a href="#2">Ivo Drummle</a><a href="#3">Noor Bexley</a><a href="#4">Yara Tindale</a></div>
<script>
let n = 0;
document.addEventListener("click", e => {
  e.preventDefault();
  const text = new Date().toLocaleTimeString() + " clicked: " + e.target.textContent;
  document.querySelector("#log").textContent = text; console.log(text);
});
setInterval(() => {
  if (n === 6) return;
  const a = document.createElement("a"); a.href = "#n"; a.textContent = "New row " + ++n;
  document.querySelector("#list").prepend(a);
  const t = performance.now(); while (performance.now() - t < 1500);
}, 4000);
</script>
```

2. 用 #7023（9091466a4f）的代码启动 SGLive 桌面模式。

## 做 10 次

1. **每次都新开一个 Chrome 窗口**打开 `busy.html`。问题只在 SGLive 还不知道这个页面会不会回答时出现，通常就是窗口里的第一次点击。
2. 页面打开后马上说：“点一下 Noor Bexley”。不要碰鼠标。
3. 看页面顶部写的是哪一行，记下来，然后关掉窗口。

点击要正好落在卡住的那 1.5 秒里才算数，所以不是每次都会碰上。

## 看什么

| 页面顶部 | SGLive 日志 | 说明 |
|---|---|---|
| Noor Bexley | 点击成功 | 正常 |
| 别的行 | 点击成功，目标是 Noor Bexley | **问题复现** |
| 没有点击 | “Action target changed before dispatch” 等 | 被拒绝，没有点错 |

模型自己选错行不算复现：要看日志里的目标是不是 Noor Bexley。

## 请留下

* 10 次的记录：第几次、页面顶部的文字（含时间）、日志里的目标。
* 点错那几次的 SGLive 会话日志，从说话到点击结束。
* 整个过程的录屏，最好能看到鼠标和页面顶部。
* Mac 型号、macOS 版本、Chrome 版本。

**复现了**：就把 326a69ec90 的改动加上，再做同样 10 次，应当没有点错；日志里出现 “The page gave no answer and may be busy” 是对的。
**没有复现**：也请把记录发回来，这个改动就先不加。
