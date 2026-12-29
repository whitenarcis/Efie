package main

import (
	"context"
	"fmt"
	"log"
	"os"

	xmpp "github.com/meszmate/xmpp-go"
	"github.com/meszmate/xmpp-go/jid"
	"github.com/meszmate/xmpp-go/plugins/carbons"
	"github.com/meszmate/xmpp-go/plugins/disco"
	"github.com/meszmate/xmpp-go/plugins/roster"
	"github.com/meszmate/xmpp-go/stanza"
	"github.com/pelletier/go-toml"
)

type Config struct {
	XMPP XMPP `toml:"XMPP"`
}

type XMPP struct {
	JID      string `toml:"JID"`
	Password string `toml:"Password"`
}

func main() {
	connect()
}
func connect() {
	fmt.Println("Hello World")
	// Читаю файл
	raw, err := os.ReadFile("xmpp-client/xmpp-client.toml")
	if err != nil {
		log.Fatal("Не удалось прочитать файл:", err)
	}

	// Пишу TOML в структуру
	var cfg Config
	if err := toml.Unmarshal(raw, &cfg); err != nil {
		log.Fatal("Ошибка парсинга TOML:", err)
	}
	addr := jid.MustParse(cfg.XMPP.JID)
	client, err := xmpp.NewClient(addr, cfg.XMPP.Password,
		xmpp.WithSASLMechanisms("SCRAM-SHA-512", "SCRAM-SHA-256", "SCRAM-SHA-1", "PLAIN"),
		//эти саслы обязательны для xmpp.is(в шаблоне их не было)
		xmpp.WithPlugins(
			disco.New(),
			roster.New(),
			carbons.New(),
		),
	)
	if err != nil {
		log.Fatal(err)
	}
	defer client.Close()

	ctx := context.Background()
	if err := client.Connect(ctx); err != nil {
		log.Fatal(err)
	}
	msg := stanza.NewMessage(stanza.MessageChat)
	msg.To = jid.MustParse("firstgoy@xmpp.is")
	msg.Body = "Hello World!"
	_ = client.Send(ctx, msg)
	// Send a message
	// Use plugins
	// Handle incoming stanzas
}
