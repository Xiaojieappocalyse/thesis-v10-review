# GitHub 配置与交接说明（2027-01-02）

> 用途：让后续模型/工具能继续使用 GitHub，而**不需要你把 token 写进任何文件**。
> 安全原则：token 只放在本机 Windows 凭据管理器；这里不写、不复制、不导出 token。

---

## 1. 机器可读配置（可复制给脚本）

```json
{
  "owner": "Xiaojieappocalyse",
  "repo": "thesis-v10-review",
  "url": "https://github.com/Xiaojieappocalyse/thesis-v10-review",
  "branch": "main",
  "auth": "credential_manager",
  "protocol": "https",
  "credential_host": "github.com",
  "upload_mode": "git_push",
  "fallback_upload_mode": "contents_api",
  "local_root": "E:\\临时\\26大四上\\毕业论文",
  "remote_root_on_repo": "v10.3F_implementation_20270102",
  "notes": "token 不入文件；凭据从 Windows Credential Manager 读取"
}
```

---

## 2. 凭据获取方式（推荐）

### 2.1 通过 Git Credential Manager 读取 token

在 Python 里用下面方式读取 token，**不要打印、不要写文件**：

```python
import subprocess

def get_github_token():
    p = subprocess.run(
        ["git", "-c", "credential.helper=manager", "credential", "fill"],
        input="protocol=https\nhost=github.com\nusername=Xiaojieappocalyse\n\n",
        text=True,
        capture_output=True,
    )
    for line in p.stdout.splitlines():
        if line.startswith("password="):
            return line.split("=", 1)[1]
    raise RuntimeError("无法从 Windows Credential Manager 读取 GitHub token")
```

### 2.2 命令行方式（不适合直接用）

Git Bash 里可能会因为 `/dev/tty` 问题失败；如果要用命令行，建议在 PowerShell 或 Python 里跑：

```powershell
"protocol=https`nhost=github.com`nusername=Xiaojieappocalyse`n`n" | git -c credential.helper=manager credential fill
```

---

## 3. GitHub API 上传规范

**当前主用上传方式是 `git push`**（已在 2027-01-02 验证成功，manifest 与 GitHub blob 逐条 0 mismatch）；下面的 GitHub Contents API 仅作为逐文件备选方案。批量上传必须用 `git push`，避免逐文件 PUT 产生大量 commit 与 manifest 漂移。

### 3.1 基本信息

- API base：`https://api.github.com/repos/Xiaojieappocalyse/thesis-v10-review/contents/`
- 默认分支：`main`
- 上传远端根目录：`v10.3F_implementation_20270102/`

### 3.2 上传文件流程

1. 读取文件内容；
2. `base64.b64encode(...)`；
3. `PUT` 到 `contents/<remote_path>`；
4. 若远端已存在，要先 `GET` 拿到 `sha`，PUT 时带上；
5. commit message 用 `Add <remote_path>` 或 `Update <remote_path>`。

### 3.3 最小上传示例（安全版）

```python
import base64, json, subprocess, urllib.request, urllib.parse

OWNER = "Xiaojieappocalyse"
REPO = "thesis-v10-review"
BRANCH = "main"

def api(method, path, data=None, token=None):
    url = f"https://api.github.com/repos/{OWNER}/{REPO}/contents/{urllib.parse.quote(path, safe='/')}"
    if method == "GET":
        url += f"?ref={BRANCH}"
    body = json.dumps(data, ensure_ascii=False).encode("utf-8") if data is not None else None
    req = urllib.request.Request(
        url,
        data=body,
        method=method,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "User-Agent": "local-upload",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read().decode("utf-8")
    except Exception as e:
        return None, repr(e)

def put_file(local_path, remote_path, token):
    with open(local_path, "rb") as f:
        content = f.read()

    s, b = api("GET", remote_path, token=token)
    sha = None
    if s == 200:
        sha = json.loads(b).get("sha")

    payload = {
        "message": ("Update " if sha else "Add ") + remote_path,
        "content": base64.b64encode(content).decode("ascii"),
        "branch": BRANCH,
    }
    if sha:
        payload["sha"] = sha

    s, b = api("PUT", remote_path, payload, token=token)
    return s, b

# 用法：
# token = get_github_token()
# put_file(r"E:\临时\26大四上\毕业论文\32_v10.3F_工程实现_20270102\README.md",
#          "v10.3F_implementation_20270102/README.md", token)
```

---

## 4. 仓库目录约定

远端主目录：

```text
v10.3F_implementation_20270102/
```

主要子目录：

```text
README.md
obs_spec_v10.3F_26D.md
engineering_gap_report.md
PLAN_Day2-4_工程销账_20270102.md
DAY2_进展_20270102.md
PLAN_Day3_20270102.md
DAY3_进展_20270102.md
evidence/
sim/
SOURCE_MANIFEST_sha256.txt
README_记忆交接_20270102.md
GITHUB_CONFIG_20270102.md
GITHUB_CONFIG.json
```

注意：

- 不要上传 `05_模型与实验/datasets/`
- 不要上传模型权重、日志、原始结果
- 不要上传任何 token、API key、`vm.env`
- 不要改根目录原有 9 个文件（多份报告引用其 SHA）

---

## 5. 当前使用的本地分支说明

本地分支：

```text
v10.3f-implementation
```

当前主用工作流（已验证）：

1. 在本地 `07_仿真原型_可行性验证/sim/` 改代码、跑测试（`C:\Python314\python.exe -m unittest discover -s tests -p "test_*.py"`，当前 96 tests OK）；
2. 临时目录浅克隆 `https://github.com/Xiaojieappocalyse/thesis-v10-review.git`，把受控文件按 `SOURCE_MANIFEST_sha256.txt` 同步到 `v10.3F_implementation_20270102/`；
3. 刷新 `SOURCE_MANIFEST_sha256.txt` 并校验工作副本 0 mismatch；
4. 提交并推送（2027-01-02 起直接 `git push` 即可）：
   ```bash
   GIT_TERMINAL_PROMPT=0 git push origin HEAD:main
   ```
5. 校验 GitHub `HEAD` 上所有 manifest 条目的 blob 原始字节 SHA256 一致（0 mismatch）。

说明：2027-01-02 已修复本机凭据配置——删除全局空的 `[credential] helper =`（由系统级 `manager` 单一生效）、固定 `credential.https://github.com.username = Xiaojieappocalyse`、设置 `credential.guiInteractive = false`。效果：普通 `git push` 自动从 Windows 凭据管理器读取 token，不再弹账号选择框或输入提示，token 不落盘，也不再需要 `-c credential.helper=manager`（该参数仅作其他机器/重置后的兜底）。本地 `v10.3f-implementation` 分支**无 remote**，只是历史基线，勿直接 push；上传走临时克隆目录到远端 `main`。

---

## 6. 给下一个模型/工具的使用说明

如果你把这份文件和交接文档一起给下一个模型，它应该先读：

1. `README_记忆交接_20270102.md`
2. `GITHUB_CONFIG_20270102.md`
3. `SOURCE_MANIFEST_sha256.txt`
4. `PLAN_Day2-4_工程销账_20270102.md`
5. `DAY3_进展_20270102.md`
6. `evidence/Day4B_policy_security.md`（历史基线，已 superseded）

最新整改证据还应读 `evidence/Day4B_Independent_Adversarial_Audit_Fixes.md`、`evidence/Day4B_Round2_P0_Fixes.md` 与 `evidence/Day4B_clean_env_rerun.log`。

然后它可以：

1. 直接 `git push`（凭据由 Windows 凭据管理器自动提供；或在脚本中用 `get_github_token()` 读取）；
2. 按第 5 节主用 `git push` 流程批量上传，Contents API 仅作单文件备选；
3. 不需要你重新提供 token；
4. 不需要把 token 写进任何文件。

---

## 7. 安全红线

不要做这些：

- ❌ 把 token 写进本文件
- ❌ 把 token 写进 Python 脚本
- ❌ 把 token 放到 `.env`、`.zcode`、聊天记录、日志里
- ❌ 上传 `datasets/`、模型权重、日志、原始结果
- ❌ 上传 API key、`vm.env`
- ❌ 上传根目录原有 9 个文件的修改版

允许做这些：

- ✅ 从 Windows Credential Manager 读取 token（全局 `credential.helper=manager`，普通 `git push` 自动读取）
- ✅ 用 `git push`（主用）或 GitHub Contents API（备选）上传代码/文档/测试
- ✅ 上传 `sim/`、`tests/`、`evidence/`、`README.md`
- ✅ 更新 `SOURCE_MANIFEST_sha256.txt`
