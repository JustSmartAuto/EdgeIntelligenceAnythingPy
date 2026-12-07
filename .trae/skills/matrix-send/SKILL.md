---
name: matrix-send
description: 向预设的 Matrix 房间发送文本消息。当用户要求发送 Matrix 消息、通知默认房间或使用 matrix-send 时使用。
---

# Matrix 消息发送

使用同目录下的 Go CLI 向默认 Matrix 房间发送纯文本消息。默认服务器、房间 ID 和访问令牌已配置在 `main.go` 中，无需额外设置。

## 发送消息

在本 skill 所在目录执行：

```sh
go run . "要发送的消息"
```

如果已构建可执行文件，也可以执行：

```sh
./matrix-send.exe "要发送的消息"
```

不传消息参数时发送 `hello`。多个参数会用空格拼接。发送成功后，命令输出 Matrix 返回的事件 ID；失败时输出服务器错误并以非零状态退出。

## 可选配置

仅在用户要求更改目标或凭据时，通过环境变量覆盖默认值：

- `MATRIX_HOMESERVER`：Matrix 服务器地址
- `MATRIX_ROOM_ID`：房间 ID
- `MATRIX_ACCESS_TOKEN`：访问令牌

例如：

```sh
MATRIX_ROOM_ID='!other-room:example.org' go run . "hello"
```

不要在回复中打印访问令牌，也不要把令牌写入日志或新文件。
