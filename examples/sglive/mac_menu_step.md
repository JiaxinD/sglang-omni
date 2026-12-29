# 真 Mac 步骤：打开的菜单有没有进 SGLive 的清单

**想知道什么**：页面内容多时，SGLive 的 60 个名额会不会先被页面用完，让打开的菜单一项都进不了清单。
脚本只读，不点击、不改任何东西；输出只有角色和数量，没有名字、邮件或网址。

## 步骤

1. 用 main 的代码，把 `mac_menu_probe.py` 放进 `examples/sglive`。
2. 在这个目录运行 `python mac_menu_probe.py`，然后在 6 秒内切到 Chrome、打开要看的菜单，别再动鼠标，等脚本输出。终端需要有“辅助功能”权限。
3. 每种情况做 2 次：
   * 网页邮箱，邮件列表是满的，打开右上角头像的账号菜单
   * 同一页，打开“移到”之类的普通菜单
   * 同一页，不打开任何菜单（对照）
   * 另一个内容多的网站，打开它的账号菜单或应用菜单

## 看最后一行

| 输出 | 说明 |
|---|---|
| `in the menu: 6 on screen, 0 of them in the list` | **问题存在**，而且新的顺序能修 |
| `in the menu: 6 on screen, 6 of them in the list` | 这种情况没有问题 |
| `no menu, dialog or frame has the focus`，而菜单确实开着 | 焦点不在菜单里，新的顺序帮不上 |

请把每次的完整输出、是哪种情况，以及 macOS 和 Chrome 版本发回来。
