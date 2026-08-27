package main

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

func TestExecuteSendsWorkerCredentials(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("X-Worker-Token") != "secret" {
			t.Fatalf("missing token")
		}
		if r.Header.Get("X-Worker-ID") != "worker-1" {
			t.Fatalf("missing worker id")
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"status":"completed"}`))
	}))
	defer server.Close()
	d := dispatcher{cfg: config{APIBaseURL: server.URL, Token: "secret", Consumer: "worker-1"}, httpClient: &http.Client{Timeout: time.Second}}
	if err := d.execute(context.Background(), "task-1"); err != nil {
		t.Fatal(err)
	}
}

func TestExecuteRejectsServerFailure(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(503) }))
	defer server.Close()
	d := dispatcher{cfg: config{APIBaseURL: server.URL, Token: "secret", Consumer: "worker-1"}, httpClient: server.Client()}
	if err := d.execute(context.Background(), "task-1"); err == nil {
		t.Fatal("expected error")
	}
}
