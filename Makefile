VENV ?= $(HOME)/.venvs/atcd
PYTHON := $(VENV)/bin/python
PIP := $(VENV)/bin/pip
PYTEST := $(VENV)/bin/pytest
GOBIN := $(HOME)/go/bin
PATH := /usr/local/go/bin:$(GOBIN):$(PATH)

.PHONY: setup proto build-go bench-go test-py test-go test clean

setup:
	python3 -m venv "$(VENV)"
	"$(PIP)" install --upgrade pip
	"$(PIP)" install -e ".[dev]"
	go install google.golang.org/protobuf/cmd/protoc-gen-go@v1.36.5
	go install google.golang.org/grpc/cmd/protoc-gen-go-grpc@v1.5.1

proto:
	mkdir -p gen/python/atcd/v1 gen/go/atcd/v1
	touch gen/python/atcd/__init__.py gen/python/atcd/v1/__init__.py
	"$(PYTHON)" -m grpc_tools.protoc \
		-I proto \
		--python_out=gen/python \
		--grpc_python_out=gen/python \
		--plugin=protoc-gen-go="$(GOBIN)/protoc-gen-go" \
		--plugin=protoc-gen-go-grpc="$(GOBIN)/protoc-gen-go-grpc" \
		--go_out=gen/go \
		--go_opt=paths=source_relative \
		--go-grpc_out=gen/go \
		--go-grpc_opt=paths=source_relative \
		proto/atcd/v1/control.proto
	go mod tidy

build-go:
	mkdir -p bin
	go build -o bin/atcd-native ./gateway/cmd/atcd-native
	go build -o bin/gateway ./gateway/cmd/gateway
	go build -o bin/worker ./gateway/cmd/worker
	go build -o bin/loadgen ./gateway/cmd/loadgen

bench-go:
	go test -bench=. -benchmem -benchtime=500ms ./gateway/internal/...

test-py:
	"$(PYTEST)" -v

test-go:
	go test -v -race ./gateway/... ./gen/go/...

test: test-py test-go

clean:
	rm -rf gen/ bin/ .pytest_cache/
