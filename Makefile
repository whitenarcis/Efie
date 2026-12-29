.PHONY: build
build:
	mkdir -p build
	GOOS=$(TARGET_OS) GOARCH=$(TARGET_ARCH) go build -o build/modules/xmpp-client/xmpp-client ./cmd/xmpp-client
	GOOS=$(TARGET_OS) GOARCH=$(TARGET_ARCH) go build -o build/modules/telegram-client/auth ./cmd/telegram-client/auth
	GOOS=$(TARGET_OS) GOARCH=$(TARGET_ARCH) go build -o build/modules/telegram-client/client ./cmd/telegram-client/client
	cp config-templates/telegram-client.toml build/modules/telegram-client/telegram-client.toml
	cp config-templates/xmpp-client.toml build/modules/xmpp-client/xmpp-client.toml