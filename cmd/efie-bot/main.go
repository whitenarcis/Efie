package main

import (
	"fmt"
	"log"
	"os"

	"github.com/pelletier/go-toml"
)

// Описываю структуру TOML
type Config struct {
	Telegram Telegram `toml:"Telegram"`
}

type Telegram struct {
	AppID       int    `toml:"appID"`
	AppHash     string `toml:"appHash"`
	SessionFile string `toml:"sessionFile"`
}

func main() {
	// Читаю файл
	raw, err := os.ReadFile("secret-pref.toml")
	if err != nil {
		log.Fatal("Не удалось прочитать файл:", err)
	}

	// Пишу TOML в структуру
	var cfg Config
	if err := toml.Unmarshal(raw, &cfg); err != nil {
		log.Fatal("Ошибка парсинга TOML:", err)
	}

	fmt.Println(cfg.Telegram.AppHash, cfg.Telegram.AppID, cfg.Telegram.SessionFile)
}
