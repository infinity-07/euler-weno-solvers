# 编译器（需要 MinGW/MSYS2 或 GCC）
CXX = g++

# 编译选项
CXXFLAGS = -Wall -O2 -std=c++17 -march=native
DEPFLAGS = -MMD -MP

# 目录路径
SRC_DIR   = src
BUILD_DIR = build
BIN_DIR   = bin
OUT_DIR   = output

# 每个 .cpp 文件对应一个独立可执行文件
SRCS    = $(wildcard $(SRC_DIR)/*.cpp)
OBJS    = $(patsubst $(SRC_DIR)/%.cpp, $(BUILD_DIR)/%.o, $(SRCS))
DEPS    = $(patsubst $(SRC_DIR)/%.cpp, $(BUILD_DIR)/%.d, $(SRCS))
TARGETS = $(patsubst $(SRC_DIR)/%.cpp, $(BIN_DIR)/%.exe, $(SRCS))

# 确保目录存在（需要 MSYS2/Git Bash 环境）
$(shell mkdir -p $(BUILD_DIR) $(BIN_DIR) $(OUT_DIR))

.PHONY: all clean

all: $(TARGETS)

# 每个可执行文件由对应的 .o 文件链接生成
$(BIN_DIR)/%.exe: $(BUILD_DIR)/%.o
	$(CXX) $(CXXFLAGS) $^ -o $@

# 编译规则：.cpp → .o，同时生成依赖文件 .d
$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cpp
	$(CXX) $(CXXFLAGS) $(DEPFLAGS) -c $< -o $@

# 自动包含头文件依赖
-include $(DEPS)

clean:
	rm -rf $(BUILD_DIR) $(BIN_DIR)
