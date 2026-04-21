package main

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"mime"
	"net/http"
	"path/filepath"
	"time"
)

type Config struct {
	Mode       string // "maas" or "selfhosted"
	APIKey     string
	APIURL     string
	Model      string
	TimeoutSec int
}

type Client struct {
	config Config
	http   *http.Client
}

func NewClient(cfg Config) *Client {
	if cfg.TimeoutSec == 0 {
		cfg.TimeoutSec = 120 // Default 2 minutes
	}
	if cfg.Mode == "" {
		cfg.Mode = "maas"
	}
	if cfg.APIURL == "" && cfg.Mode == "maas" {
		cfg.APIURL = "https://open.bigmodel.cn/api/paas/v4/layout_parsing"
	} else if cfg.APIURL == "" && cfg.Mode == "selfhosted" {
		cfg.APIURL = "http://localhost:8080/v1/chat/completions" // Example default
	}
	if cfg.Model == "" {
		if cfg.Mode == "maas" {
			cfg.Model = "glm-ocr"
		} else {
			cfg.Model = "glm-ocr" // can be something else depending on vllm startup
		}
	}

	return &Client{
		config: cfg,
		http: &http.Client{
			Timeout: time.Duration(cfg.TimeoutSec) * time.Second,
		},
	}
}

func (c *Client) Parse(filePath string, fileData []byte) (string, string, error) {
	mimeType := getMimeType(filePath, fileData)
	base64Data := base64.StdEncoding.EncodeToString(fileData)

	if c.config.Mode == "maas" {
		return c.callMaaS(mimeType, base64Data)
	} else {
		return c.callSelfHosted(mimeType, base64Data)
	}
}

func getMimeType(filePath string, data []byte) string {
	ext := filepath.Ext(filePath)
	mimeType := mime.TypeByExtension(ext)
	if mimeType == "" {
		// Fallback sniffing
		if bytes.HasPrefix(data, []byte("%PDF-")) {
			return "application/pdf"
		}
		if bytes.HasPrefix(data, []byte("\x89PNG\r\n\x1a\n")) {
			return "image/png"
		}
		if bytes.HasPrefix(data, []byte("\xff\xd8\xff")) {
			return "image/jpeg"
		}
		return "application/octet-stream"
	}
	return mimeType
}

func (c *Client) callMaaS(mimeType string, base64Data string) (string, string, error) {
	dataURI := fmt.Sprintf("data:%s;base64,%s", mimeType, base64Data)

	reqBody := map[string]interface{}{
		"model": c.config.Model,
		"file":  dataURI,
	}

	jsonBody, _ := json.Marshal(reqBody)

	req, err := http.NewRequest("POST", c.config.APIURL, bytes.NewBuffer(jsonBody))
	if err != nil {
		return "", "", err
	}

	req.Header.Set("Content-Type", "application/json")
	if c.config.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.config.APIKey)
	}

	resp, err := c.http.Do(req)
	if err != nil {
		return "", "", err
	}
	defer resp.Body.Close()

	bodyBytes, _ := io.ReadAll(resp.Body)

	if resp.StatusCode != 200 {
		return "", "", fmt.Errorf("API error: status %d, body: %s", resp.StatusCode, string(bodyBytes))
	}

	var res map[string]interface{}
	if err := json.Unmarshal(bodyBytes, &res); err != nil {
		return "", "", err
	}

	mdResult := ""
	if md, ok := res["md_results"].(string); ok {
		mdResult = md
	}

	jsonResultStr := ""
	if layout, ok := res["layout_details"]; ok {
		jsonBytes, _ := json.Marshal(layout)
		jsonResultStr = string(jsonBytes)
	}

	return mdResult, jsonResultStr, nil
}

func (c *Client) callSelfHosted(mimeType string, base64Data string) (string, string, error) {
	// OpenAI compatible format
	dataURI := fmt.Sprintf("data:%s;base64,%s", mimeType, base64Data)

	reqBody := map[string]interface{}{
		"model": c.config.Model,
		"messages": []map[string]interface{}{
			{
				"role": "user",
				"content": []map[string]interface{}{
					{
						"type": "text",
						"text": "Please recognize the text and layout in this image.",
					},
					{
						"type": "image_url",
						"image_url": map[string]string{
							"url": dataURI,
						},
					},
				},
			},
		},
	}

	jsonBody, _ := json.Marshal(reqBody)

	req, err := http.NewRequest("POST", c.config.APIURL, bytes.NewBuffer(jsonBody))
	if err != nil {
		return "", "", err
	}

	req.Header.Set("Content-Type", "application/json")
	if c.config.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.config.APIKey)
	}

	resp, err := c.http.Do(req)
	if err != nil {
		return "", "", err
	}
	defer resp.Body.Close()

	bodyBytes, _ := io.ReadAll(resp.Body)

	if resp.StatusCode != 200 {
		return "", "", fmt.Errorf("API error: status %d, body: %s", resp.StatusCode, string(bodyBytes))
	}

	var res map[string]interface{}
	if err := json.Unmarshal(bodyBytes, &res); err != nil {
		return "", "", err
	}

	mdResult := ""
	if choices, ok := res["choices"].([]interface{}); ok && len(choices) > 0 {
		if choice, ok := choices[0].(map[string]interface{}); ok {
			if message, ok := choice["message"].(map[string]interface{}); ok {
				if content, ok := message["content"].(string); ok {
					mdResult = content
				}
			}
		}
	}

	// In the basic self-hosted mode via simple vLLM/OpenAI endpoint,
	// it typically only returns the markdown string. So JSON output might be empty or we derive it.
	jsonResultStr := "{}"

	return mdResult, jsonResultStr, nil
}
