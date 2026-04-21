package main

import (
	"flag"
	"fmt"
	"log"
	"os"
	"sync"
)

func main() {
	mode := flag.String("mode", "maas", "Mode to run in: 'maas' or 'selfhosted'")
	apiKey := flag.String("api-key", os.Getenv("ZHIPU_API_KEY"), "API Key (defaults to ZHIPU_API_KEY env var)")
	apiUrl := flag.String("api-url", "", "Custom API URL")
	model := flag.String("model", "", "Model name")
	dbPath := flag.String("db", "glmocr.db", "Path to SQLite database")

	flag.Parse()

	files := flag.Args()
	if len(files) == 0 {
		fmt.Println("Usage: go-glmocr [options] <file1> <file2> ...")
		flag.PrintDefaults()
		os.Exit(1)
	}

	// Initialize DB
	dbManager, err := InitDB(*dbPath)
	if err != nil {
		log.Fatalf("Failed to initialize database: %v", err)
	}
	defer dbManager.Close()

	// Initialize Client
	cfg := Config{
		Mode:   *mode,
		APIKey: *apiKey,
		APIURL: *apiUrl,
		Model:  *model,
	}
	client := NewClient(cfg)

	fmt.Printf("Starting GLM-OCR parsing in %s mode. Files to process: %d\n", *mode, len(files))

	var wg sync.WaitGroup
	resultsCh := make(chan string, len(files))

	// Create a buffered channel to act as a semaphore
	maxGoroutines := 10
	sem := make(chan struct{}, maxGoroutines)

	for _, file := range files {
		wg.Add(1)
		sem <- struct{}{} // Acquire a token

		go func(f string) {
			defer wg.Done()
			defer func() { <-sem }() // Release the token

			fmt.Printf("Processing: %s\n", f)

			// 1. Read file to get inputData for saving to DB
			inputData, err := os.ReadFile(f)
			if err != nil {
				resultsCh <- fmt.Sprintf("Error reading %s: %v", f, err)
				return
			}
			inputType := getMimeType(f, inputData)

			// 2. Parse file
			mdResult, jsonResult, err := client.Parse(f, inputData)
			if err != nil {
				resultsCh <- fmt.Sprintf("Error parsing %s: %v", f, err)
				return
			}

			// 3. Save to DB
			id, err := dbManager.InsertRecord(inputType, inputData, mdResult, jsonResult)
			if err != nil {
				resultsCh <- fmt.Sprintf("Error saving %s to DB: %v", f, err)
				return
			}

			resultsCh <- fmt.Sprintf("Success! File %s parsed and saved to DB with ID: %d", f, id)
		}(file)
	}

	wg.Wait()
	close(resultsCh)

	fmt.Println("\n--- Results ---")
	for res := range resultsCh {
		fmt.Println(res)
	}
}
