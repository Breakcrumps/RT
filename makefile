CC := gcc
STD := -std=c23
WARN := -Wall -Wextra -Wpedantic
INCS := -Isrc -Iexternal
OMP := -fopenmp
OPT := -O3 -march=native -ffast-math -flto=auto -s

SRCS := $(wildcard src/*.c) $(wildcard history/*.c) main.c
HDRS := $(wildcard src/*.h)

ifeq ($(OS),Windows_NT)
    TARGET := raytracer.exe
    RM := cmd /c del /f /q
    LIBS :=
else
    TARGET := raytracer
    RM := rm -f
    LIBS := -lm
endif

CFLAGS := $(STD) $(WARN) $(INCS) $(OMP) $(OPT)

.PHONY: all debug clean run

all: $(TARGET)

debug: OPT := -O0 -g3 -DDEBUG
debug: $(TARGET)

$(TARGET): $(SRCS) $(HDRS)
	$(CC) $(CFLAGS) $(SRCS) -o $(TARGET) $(LIBS)

run: $(TARGET)
	./$(TARGET)

clean:
	-$(RM) $(TARGET)
