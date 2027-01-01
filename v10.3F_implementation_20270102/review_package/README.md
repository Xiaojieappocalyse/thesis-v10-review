# 给 GPT 的代码审查包（2027-01-02）

用于“v10.3-F 代码 · 5 轮黑盒审查”。本目录是独立压缩包，方便直接作为附件上传给 GPT（解决 GitHub raw/sim 目录读取受限的问题）。

## 文件

- `v10.3F_code_review_20270102.zip`：主包（55 个条目）
  - `v10.3F_implementation_20270102/`：README、26D 规范、差距报告、审查提示词、SHA 清单、`sim/` 全部 `.py`、`sim/tests/`、`sim/calib/calib_v11.json`、`sim/ukdale_house2_hourly.json`
  - `v10.3-F_路线评估_20270102/`：`00_方案_GPT_v10.3-F_20270102.md`、`09_启动验收闭环表_v10.3-F.1_20270102.md`
  - `README_先读我.txt`
- `v10.3F_code_review_bundle_20270102.md`：单文件合订本（按文件拼接；ZIP 不便时备用，约 260 KB）
- `SHA256.txt`：本目录三个文件的校验值

## 已核对

- ZIP 大小：120,698 bytes；SHA256：`35a6740ef18707bb12d06fa39cfe0eebb007da5a8243a21b36ea7d66d6cc8e97`
- 合订本大小：260,131 bytes；SHA256：`66b827e4f976e49a9ea243e3058cc6f7e32c8af553b092f7a0698dfc96bbb554`
- 不含：`models/`、`logs/`、`results/`、`datasets/`、API key、`.env`/`vm.env`。
- 未加密码：源代码已经在公开仓库中，ZIP 加锁不增加保密性；且加密 ZIP 可能让 GPT 无法解压。若确实需要加密副本，可单独生成并把密码只发给用户、不写入仓库。

## 给 GPT 的使用方式

1. 下载 `v10.3F_code_review_20270102.zip`；
2. 在 GPT 对话中作为附件上传；
3. 粘贴 `PROMPT_代码五轮黑盒审查.md` 的提示词，并说明“附件就是提示词中的代码目录；请直接解压审查”。

如果附件无法解压，备用上传 `v10.3F_code_review_bundle_20270102.md`，并告知“按 FILE: 路径 区分文件，行号以文件自身为准”。
