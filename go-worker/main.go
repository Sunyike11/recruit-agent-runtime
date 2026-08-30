package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/redis/go-redis/v9"
)

type config struct {
	RedisURL    string
	APIBaseURL  string
	Token       string
	Stream      string
	Group       string
	Consumer    string
	MaxAttempts int
	Block       time.Duration
	ReclaimIdle time.Duration
	Concurrency int
}

func loadConfig() (config, error) {
	host, _ := os.Hostname()
	c := config{
		RedisURL: os.Getenv("RECRUIT_REDIS_URL"), APIBaseURL: os.Getenv("RECRUIT_API_BASE_URL"),
		Token: os.Getenv("RECRUIT_WORKER_TOKEN"), Stream: envOr("RECRUIT_TASK_STREAM", "recruit:tasks"),
		Group:       envOr("RECRUIT_TASK_GROUP", "recruit-workers"),
		Consumer:    envOr("RECRUIT_WORKER_ID", fmt.Sprintf("go-%s-%d", host, os.Getpid())),
		MaxAttempts: envInt("RECRUIT_MAX_ATTEMPTS", 3), Block: 2 * time.Second,
		ReclaimIdle: time.Duration(envInt("RECRUIT_RECLAIM_IDLE_SECONDS", 180)) * time.Second,
		Concurrency: envInt("RECRUIT_WORKER_CONCURRENCY", 4),
	}
	if c.RedisURL == "" || c.APIBaseURL == "" || c.Token == "" {
		return c, errors.New("RECRUIT_REDIS_URL, RECRUIT_API_BASE_URL and RECRUIT_WORKER_TOKEN are required")
	}
	return c, nil
}

type dispatcher struct {
	cfg        config
	rdb        *redis.Client
	httpClient *http.Client
}

func (d *dispatcher) run(ctx context.Context) error {
	if err := d.rdb.XGroupCreateMkStream(ctx, d.cfg.Stream, d.cfg.Group, "0").Err(); err != nil && !isBusyGroup(err) {
		return err
	}
	go d.heartbeat(ctx)
	semaphore := make(chan struct{}, d.cfg.Concurrency)
	var inFlight sync.WaitGroup
	defer inFlight.Wait()
	for ctx.Err() == nil {
		messages, err := d.claimStale(ctx)
		if err != nil && !errors.Is(err, redis.Nil) {
			log.Printf("reclaim error: %v", err)
		}
		if len(messages) == 0 {
			streams, readErr := d.rdb.XReadGroup(ctx, &redis.XReadGroupArgs{
				Group: d.cfg.Group, Consumer: d.cfg.Consumer, Streams: []string{d.cfg.Stream, ">"}, Count: 1, Block: d.cfg.Block,
			}).Result()
			if readErr != nil {
				if errors.Is(readErr, redis.Nil) || ctx.Err() != nil {
					continue
				}
				return readErr
			}
			if len(streams) > 0 {
				messages = streams[0].Messages
			}
		}
		for _, message := range messages {
			select {
			case semaphore <- struct{}{}:
				inFlight.Add(1)
				go func(item redis.XMessage) {
					defer inFlight.Done()
					defer func() { <-semaphore }()
					d.handle(context.Background(), item)
				}(message)
			case <-ctx.Done():
				return ctx.Err()
			}
		}
	}
	return ctx.Err()
}

func (d *dispatcher) claimStale(ctx context.Context) ([]redis.XMessage, error) {
	messages, _, err := d.rdb.XAutoClaim(ctx, &redis.XAutoClaimArgs{
		Stream: d.cfg.Stream, Group: d.cfg.Group, Consumer: d.cfg.Consumer,
		MinIdle: d.cfg.ReclaimIdle, Start: "0-0", Count: 1,
	}).Result()
	return messages, err
}

func (d *dispatcher) handle(ctx context.Context, message redis.XMessage) {
	taskID := fmt.Sprint(message.Values["task_id"])
	attempt, _ := strconv.Atoi(fmt.Sprint(message.Values["attempt"]))
	if attempt < 1 {
		attempt = 1
	}
	err := d.execute(ctx, taskID)
	if err == nil {
		d.ack(ctx, message.ID)
		return
	}
	next := attempt + 1
	values := map[string]any{"task_id": taskID, "attempt": next, "error_type": "ExecutionRequestFailed", "schema_version": "1"}
	target := d.cfg.Stream + ":dlq"
	if next <= d.cfg.MaxAttempts {
		target = d.cfg.Stream + ":retry"
		if addErr := d.rdb.XAdd(ctx, &redis.XAddArgs{Stream: d.cfg.Stream, Values: map[string]any{"task_id": taskID, "attempt": next, "schema_version": "1"}}).Err(); addErr != nil {
			log.Printf("retry enqueue error task=%s: %v", taskID, addErr)
			return
		}
	}
	if addErr := d.rdb.XAdd(ctx, &redis.XAddArgs{Stream: target, Values: values}).Err(); addErr != nil {
		log.Printf("retry audit/DLQ error task=%s: %v", taskID, addErr)
		return
	}
	d.ack(ctx, message.ID)
	log.Printf("task=%s attempt=%d dispatched_to=%s error=%v", taskID, attempt, target, err)
}

func (d *dispatcher) execute(ctx context.Context, taskID string) error {
	url := fmt.Sprintf("%s/internal/worker/tasks/%s/execute", d.cfg.APIBaseURL, taskID)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(nil))
	if err != nil {
		return err
	}
	req.Header.Set("X-Worker-Token", d.cfg.Token)
	req.Header.Set("X-Worker-ID", d.cfg.Consumer)
	resp, err := d.httpClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return fmt.Errorf("execution API status %d", resp.StatusCode)
	}
	var payload struct {
		Status string `json:"status"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil {
		return err
	}
	if payload.Status == "" {
		return errors.New("execution API returned empty status")
	}
	return nil
}

func (d *dispatcher) ack(ctx context.Context, id string) {
	if err := d.rdb.XAck(ctx, d.cfg.Stream, d.cfg.Group, id).Err(); err != nil {
		log.Printf("ack error: %v", err)
		return
	}
	if err := d.rdb.XDel(ctx, d.cfg.Stream, id).Err(); err != nil {
		log.Printf("delete error: %v", err)
	}
}

func (d *dispatcher) heartbeat(ctx context.Context) {
	ticker := time.NewTicker(10 * time.Second)
	defer ticker.Stop()
	key := "recruit:worker:" + d.cfg.Consumer + ":heartbeat"
	for {
		_ = d.rdb.Set(ctx, key, time.Now().UTC().Format(time.RFC3339), 30*time.Second).Err()
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
		}
	}
}

func main() {
	cfg, err := loadConfig()
	if err != nil {
		log.Fatal(err)
	}
	options, err := redis.ParseURL(cfg.RedisURL)
	if err != nil {
		log.Fatal(err)
	}
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	d := &dispatcher{cfg: cfg, rdb: redis.NewClient(options), httpClient: &http.Client{Timeout: 130 * time.Second}}
	if err := d.run(ctx); err != nil && !errors.Is(err, context.Canceled) {
		log.Fatal(err)
	}
}

func envOr(key, fallback string) string {
	if value := os.Getenv(key); value != "" {
		return value
	}
	return fallback
}
func envInt(key string, fallback int) int {
	value, err := strconv.Atoi(os.Getenv(key))
	if err == nil && value > 0 {
		return value
	}
	return fallback
}
func isBusyGroup(err error) bool { return err != nil && strings.Contains(err.Error(), "BUSYGROUP") }
