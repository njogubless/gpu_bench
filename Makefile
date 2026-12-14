.PHONY: build test vet smoke
build:
	CGO_ENABLED=1 go build -trimpath -ldflags "-s -w" -o bin/gpubench ./cmd/gpubench
test:
	go test ./...
vet:
	go vet ./...
	test -z "$$(gofmt -l .)"
smoke: build
	./bin/gpubench compile examples/saxpy.cu
