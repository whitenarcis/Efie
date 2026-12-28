package main

import (
	"bufio"
	"context"
	"fmt"
	"os"
	"os/signal"
	"strings"

	"github.com/go-faster/errors"
	"github.com/gotd/log/logzap"
	"github.com/gotd/td/session"
	"github.com/gotd/td/telegram"
	"github.com/gotd/td/telegram/auth"
	"github.com/gotd/td/tg"
	"github.com/pelletier/go-toml"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
)

type Config struct {
	Telegram TelegramConfig `toml:"Telegram"`
}

type TelegramConfig struct {
	AppID       int    `toml:"appID"`
	AppHash     string `toml:"appHash"`
	SessionFile string `toml:"sessionFile"`
}

// Простой аутентификатор через консоль вместо gotd/td/examples
type terminalAuth struct{}

func (terminalAuth) Phone(_ context.Context) (string, error) {
	fmt.Print("Введите номер телефона (+7...): ")
	text, err := bufio.NewReader(os.Stdin).ReadString('\n')
	return strings.TrimSpace(text), err
}

func (terminalAuth) Password(_ context.Context) (string, error) {
	fmt.Print("Введите облачный пароль (2FA): ")
	text, err := bufio.NewReader(os.Stdin).ReadString('\n')
	return strings.TrimSpace(text), err
}

func (terminalAuth) Code(_ context.Context, _ *tg.AuthSentCode) (string, error) {
	fmt.Print("Введите код из Telegram: ")
	text, err := bufio.NewReader(os.Stdin).ReadString('\n')
	return strings.TrimSpace(text), err
}

func (terminalAuth) AcceptTermsOfService(_ context.Context, tos tg.HelpTermsOfService) error {
	return nil
}

func (terminalAuth) SignUp(_ context.Context) (auth.UserInfo, error) {
	return auth.UserInfo{}, errors.New("регистрация нового аккаунта не поддерживается")
}

func run(ctx context.Context) error {
	raw, err := os.ReadFile("secret-pref.toml")
	if err != nil {
		return errors.Wrap(err, "read config")
	}
	var cfg Config
	if err := toml.Unmarshal(raw, &cfg); err != nil {
		return errors.Wrap(err, "parse toml")
	}

	log, _ := zap.NewDevelopment(zap.IncreaseLevel(zapcore.InfoLevel))
	defer func() { _ = log.Sync() }()

	client := telegram.NewClient(cfg.Telegram.AppID, cfg.Telegram.AppHash, telegram.Options{
		Logger:         logzap.New(log),
		SessionStorage: &session.FileStorage{Path: cfg.Telegram.SessionFile},
	})

	flow := auth.NewFlow(terminalAuth{}, auth.SendCodeOptions{})

	return client.Run(ctx, func(ctx context.Context) error {
		status, err := client.Auth().Status(ctx)
		if err != nil {
			return errors.Wrap(err, "auth status")
		}
		if status.Authorized {
			log.Info("Сессия уже валидна, авторизация не требуется")
			return nil
		}

		if err := client.Auth().IfNecessary(ctx, flow); err != nil {
			return errors.Wrap(err, "auth flow")
		}
		log.Info("Авторизация успешна, сессия сохранена!", zap.String("file", cfg.Telegram.SessionFile))
		return nil
	})
}

func main() {
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt)
	defer cancel()
	if err := run(ctx); err != nil {
		panic(err)
	}
}
