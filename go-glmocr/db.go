package main

import (
	"database/sql"
	"fmt"
	"time"

	_ "github.com/mattn/go-sqlite3"
)

type DBManager struct {
	db *sql.DB
}

type Record struct {
	ID         int
	InputType  string
	InputData  []byte
	OutputMD   string
	OutputJSON string
	CreatedAt  time.Time
}

func InitDB(dbPath string) (*DBManager, error) {
	// Append _busy_timeout to the connection string to handle concurrent writes
	connStr := fmt.Sprintf("%s?_busy_timeout=5000", dbPath)
	db, err := sql.Open("sqlite3", connStr)
	if err != nil {
		return nil, fmt.Errorf("failed to open database: %w", err)
	}

	// Enable WAL mode
	_, err = db.Exec("PRAGMA journal_mode=WAL;")
	if err != nil {
		return nil, fmt.Errorf("failed to enable WAL mode: %w", err)
	}

	// Create table if not exists
	createTableQuery := `
	CREATE TABLE IF NOT EXISTS ocr_records (
		id INTEGER PRIMARY KEY AUTOINCREMENT,
		input_type TEXT NOT NULL,
		input_data BLOB NOT NULL,
		output_md TEXT,
		output_json TEXT,
		created_at DATETIME DEFAULT CURRENT_TIMESTAMP
	);`

	_, err = db.Exec(createTableQuery)
	if err != nil {
		return nil, fmt.Errorf("failed to create table: %w", err)
	}

	return &DBManager{db: db}, nil
}

func (m *DBManager) InsertRecord(inputType string, inputData []byte, outputMD string, outputJSON string) (int64, error) {
	query := `INSERT INTO ocr_records (input_type, input_data, output_md, output_json) VALUES (?, ?, ?, ?)`
	result, err := m.db.Exec(query, inputType, inputData, outputMD, outputJSON)
	if err != nil {
		return 0, fmt.Errorf("failed to insert record: %w", err)
	}

	id, err := result.LastInsertId()
	if err != nil {
		return 0, fmt.Errorf("failed to get last insert id: %w", err)
	}

	return id, nil
}

func (m *DBManager) Close() {
	if m.db != nil {
		m.db.Close()
	}
}
