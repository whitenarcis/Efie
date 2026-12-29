package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
)

func main() {
	apiKey := ""

	scanner := bufio.NewScanner(os.Stdin)

	for scanner.Scan() {
		msg := scanner.Text()

		body, err := json.Marshal(map[string]any{
			"model": "qwen/qwen3.8-27b",
			"messages": []map[string]string{
				{"role": "user", "content": msg},
			},
		})
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			continue
		}

		req, err := http.NewRequest(
			"POST",
			"https://api.groq.com/openai/v1/chat/completions",
			bytes.NewBuffer(body),
		)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			continue
		}

		req.Header.Set("Authorization", "Bearer "+apiKey)
		req.Header.Set("Content-Type", "application/json")

		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			continue
		}

		result, err := io.ReadAll(resp.Body)
		resp.Body.Close()

		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			continue
		}

		var response struct {
			Choices []struct {
				Message struct {
					Content string `json:"content"`
				} `json:"message"`
			} `json:"choices"`
		}

		if err := json.Unmarshal(result, &response); err != nil {
			fmt.Fprintln(os.Stderr, err)
			continue
		}

		if resp.StatusCode != http.StatusOK || len(response.Choices) == 0 {
			fmt.Fprintln(os.Stderr, string(result))
			continue
		}

		fmt.Println(response.Choices[0].Message.Content)
	}
}
