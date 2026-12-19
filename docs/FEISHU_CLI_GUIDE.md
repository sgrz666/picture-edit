# 飞书 CLI（`lark-cli`）登录与文档读写说明

本机已配置飞书 CLI 个人 DPoP 登录态（Windows Platform KSP）。后续读写团队 Wiki / 云文档时，直接复用现有凭据，无需反复重新扫码。

## 1. 可执行文件与版本差异（关键避坑）

本机存在多份 `lark-cli`，凭据兼容性不同，**必须优先使用新版**：

| 路径 | 版本 | 能否读取个人 DPoP 登录态 |
|---|---|---|
| `%LOCALAPPDATA%\npm-cache\_npx\*\node_modules\@larksuite\cli\bin\lark-cli.exe`（实测 `cca705bd6109e4e4` 等） | `1.0.101` | 可以（`tokenStatus` 为 `needs_refresh` 时会自动刷新） |
| `npx -y @larksuite/cli@latest` | 最新版 | 可以（与上方共用 `%USERPROFILE%\.lark-cli\` 与 Windows KSP） |
| `%USERPROFILE%\.local\share\qoder\lark-cli\node_modules\.bin\lark-cli.cmd` | `1.0.98` | **不行**（会误报 `User identity: missing`，只能走 `bot` 身份） |
| `%USERPROFILE%\.workbuddy-ai\binaries\node\cli-connector-packages\lark-cli.cmd` | 旧版 | **不行**（同样读不到个人 DPoP token） |

PowerShell 调用前建议先定位新版二进制：

```powershell
$cli = Get-ChildItem "$env:LOCALAPPDATA\npm-cache\_npx" -Recurse -Filter "lark-cli.exe" -ErrorAction SilentlyContinue |
    Where-Object { (& $_.FullName --version) -match '1\.0\.101|1\.0\.[1-9]\d{2}|1\.[1-9]' } |
    Select-Object -First 1 -ExpandProperty FullName
if (-not $cli) { $cli = "npx" }  # 回退时在命令前加 -y @larksuite/cli@latest
& $cli auth status
```

正常输出中 `identities.user.available` 应为 `true`（`tokenType: "DPoP"`，`dpopKeyProvider: "windows-platform-ksp"`）。若 `status` 为 `needs_refresh`，下一次 `--as user` 调用会自动续签，无需人工干预。

## 2. 重新登录（仅当 refresh token 过期或换账号）

本机 `auth status` 显示 `refreshExpiresAt` 过期后才需要重新走 Device Flow：

```powershell
# 注意：PowerShell 下重复传 --domain，不要写成逗号分隔
& $cli auth login --domain docs --domain drive --domain wiki --no-wait --json
```

拿到 `verification_url` 与 `device_code` 后：

1. 在 10 分钟内于浏览器打开 `verification_url` 完成授权。
2. 必要时生成二维码：`& $cli auth qrcode "<verification_url>" --output "$env:TEMP\feishu_qr.png"`（`--output` 仅允许当前目录、临时目录或 home `files` 目录）。
3. 授权后兑换 token：

```powershell
& $cli auth login --device-code "<device_code>"
```

**安全边界**：不要把 `appSecret`、`device_code`、`verification_url` 或个人 token 写入仓库文件或提交到 Git。

## 3. 读写 Wiki / 云文档常用命令

编辑团队 Wiki 文档时优先用 `--as user`。`bot` 身份通常只有只读权限，写操作会返回 `code: 3380004`（除非文档所有者显式把应用机器人加入「可编辑」协作者）。

```powershell
# 读取文档（outline / full）
& $cli docs +fetch --doc "https://bnu-3dv-lab.feishu.cn/wiki/<NODE_TOKEN>" --as user --scope outline

# 上传本地图片并覆盖写入 DocxXML（先切到图片所在目录，XML 内用 @./xxx.png）
Set-Location "<图片与 report.xml 所在目录>"
& $cli docs +update --doc "https://bnu-3dv-lab.feishu.cn/wiki/<NODE_TOKEN>" --as user --command overwrite --doc-format xml --content "@report.xml" --dry-run
& $cli docs +update --doc "https://bnu-3dv-lab.feishu.cn/wiki/<NODE_TOKEN>" --as user --command overwrite --doc-format xml --content "@report.xml"

# 写入后回读校验
& $cli docs +fetch --doc "https://bnu-3dv-lab.feishu.cn/wiki/<NODE_TOKEN>" --as user --detail simple > fetched.json
```

## 4. DocxXML 注意事项

- **先 `--dry-run` 再实写**：确认所有 `@./` 本地图片与 `.mmd` 画板均被识别后再执行真正上传。
- **`<callout>` 子标签限制**：仅支持 `p`、`ol`、`ul`、`checkbox` 与行内标签，禁止嵌套 `<pre>`、`<table>`、`<img>`、`<grid>`、`<whiteboard>`、`<hr>`。
- **流程图 / 架构图**：可用 `<whiteboard type="mermaid" path="@./diagram.mmd"></whiteboard>`，CLI 会在写入前自动展开并创建画板。
- **可折叠内容**：截至 `lark-cli 1.0.101` 文档规范未提供原生 `<toggle>` 标签，`html5-block` 点击展开后也不会自动刷新 iframe 高度；附录日志/SHA256 建议放在独立 `<callout>` + `<pre>` 块中，需要时在飞书网页端手动折叠标题。
