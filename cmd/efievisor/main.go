package main

import (
	"fmt"
	"os"
	"os/exec"
)

const (
	banner = "▐██████ ▐██████ ▐██ ▐██████      ▐██ ▐██ ▐██ ▐██████ ▐██████ ▐██████\n▐██     ▐██     ▐██ ▐██          ▐██ ▐██ ▐██ ▐██     ▐██ ▐██ ▐██ ▐██\n▐████   ▐████   ▐██ ▐████        ▐██ ▐██ ▐██ ▐██████ ▐██ ▐██ ▐██████\n▐██     ▐██     ▐██ ▐██          ▐██ ▐██ ▐██     ▐██ ▐██ ▐██ ▐██▐██\n▐██████ ▐██     ▐██ ▐██████       ▐████  ▐██ ▐██████ ▐██████ ▐██ ▐██"
	gray   = "\033[38;2;133;131;132m"
	creset = "\033[0m"
)

func main() {
	var choice int
	for {
		for {
			fmt.Println(gray + banner + creset)
			fmt.Println("Available modules: ")
			fmt.Println("1) xmpp-client")
			fmt.Println("2) proxy")
			fmt.Println("3) harness")
			fmt.Println("4) stop")
			_, err := fmt.Scan(&choice)
			if err == nil {
				break
			} else {
				fmt.Println("-_-")
			}
		}
		switch choice {
		case 1:
			fmt.Println("Starting XMPP client...")
			err := startXMPP()
			if err != nil {
				return
			}
			fmt.Println("Success")
		case 2:
			fmt.Println("Starting Proxy...")
		case 3:
			fmt.Println("Starting Harness...")
		case 4:
			return
		}
	}
}
func startXMPP() error {
	cmd := exec.Command("./modules/xmpp-client/xmpp-client")
	cmd.Dir = "build/modules/xmpp-client"
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr

	return cmd.Start()
}
