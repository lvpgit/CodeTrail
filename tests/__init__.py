"""CodeTrail 测试套件。

unit 包含配置、API 数据对象、Agent、子 Agent、通用函数和 tools 单元测试；integration 检查 Agent 执行链路。模型通常由 mock 替代。
可在项目根目录运行 pytest tests/unit/ 或 pytest tests/integration/；-v --tb=short 可显示详细测试名和简短堆栈。涉及 shell 的测试需先检查其进程隔离与模拟方式。
"""
