//! Integration tests for real-world usage scenarios
//!
//! These tests simulate realistic use cases like log file parsing,
//! API response streams, and mixed content processing.

use json_extractor::JsonFragmentScanner;

#[test]
fn test_log_file_with_json_fragments() {
    let log_data = br#"
[2025-01-15 10:00:00] INFO Starting application
[2025-01-15 10:00:01] DEBUG {"event":"startup","pid":1234,"memory_mb":128,"config":{"port":8080,"debug":true}}
Some random log text without JSON
[2025-01-15 10:00:02] INFO {"event":"request","method":"GET","path":"/api/users","status":200,"duration_ms":45}
More log text with [brackets] and {braces} that are not JSON
[2025-01-15 10:00:03] ERROR {"event":"error","type":"connection_failed","details":{"host":"db.example.com","port":5432,"reason":"timeout"}}
[2025-01-15 10:00:04] INFO Application running
[2025-01-15 10:00:05] DEBUG [1,2,3,4,5]
Final log line
    "#;

    let fragments = JsonFragmentScanner::scan_fragments(log_data);

    // Count complete vs incomplete
    let complete_count = fragments.iter().filter(|f| f.is_complete()).count();
    let incomplete_count = fragments.iter().filter(|f| !f.is_complete()).count();

    // Timestamps like [2025-01-15 10:00:00] are detected as bracket-matched arrays
    // Plus 3 JSON objects and 1 JSON array, giving us 12 total complete fragments:
    // - 6 timestamps: [2025-01-15 HH:MM:SS]
    // - 1 [brackets] text
    // - 1 {braces} text
    // - 3 JSON objects (startup, request, error events)
    // - 1 JSON array [1,2,3,4,5]
    assert_eq!(complete_count, 12);
    assert_eq!(incomplete_count, 0);
}

#[test]
fn test_streaming_api_responses() {
    // Test multiple complete JSON API responses in a single document
    // (Full-document architecture - no streaming support)

    let api_responses = br#"
{"user_id": 1, "name": "Alice", "email": "alice@example.com"}
{"user_id": 2, "name": "Bob", "email": "bob@example.com"}
{"user_id": 3, "name": "Charlie", "email": "charlie@example.com"}
    "#;

    let fragments = JsonFragmentScanner::scan_fragments(api_responses);

    // Should find 3 complete JSON objects
    assert_eq!(fragments.len(), 3);
    for frag in &fragments {
        assert!(frag.is_complete());
    }
}

#[test]
fn test_json_lines_format() {
    // JSON Lines format: one JSON object per line
    let json_lines = br#"
{"timestamp": "2025-01-15T10:00:00Z", "level": "INFO", "message": "Server started"}
{"timestamp": "2025-01-15T10:00:01Z", "level": "DEBUG", "message": "Request received", "details": {"ip": "192.168.1.1"}}
{"timestamp": "2025-01-15T10:00:02Z", "level": "ERROR", "message": "Database error", "stack_trace": ["line1", "line2"]}
{"timestamp": "2025-01-15T10:00:03Z", "level": "INFO", "message": "Request completed"}
    "#;

    let fragments = JsonFragmentScanner::scan_fragments(json_lines);

    assert_eq!(fragments.len(), 4);
    for frag in fragments {
        assert!(frag.is_complete());
    }
}

#[test]
fn test_websocket_message_stream() {
    // Simulate WebSocket messages arriving one at a time
    let messages: Vec<&[u8]> = vec![
        br#"{"type":"connect","client_id":"abc123"}"#,
        br#"{"type":"message","from":"user1","to":"user2","text":"Hello!"}"#,
        br#"{"type":"message","from":"user2","to":"user1","text":"Hi there!"}"#,
        br#"{"type":"disconnect","client_id":"abc123","reason":"user_logout"}"#,
    ];

    let mut all_fragments = Vec::new();

    for msg in messages {
        let frags = JsonFragmentScanner::scan_fragments(msg);
        all_fragments.extend_from_slice(&frags);
    }

    assert_eq!(all_fragments.len(), 4);
    for frag in &all_fragments {
        assert!(frag.is_complete());
    }
}

#[test]
fn test_malformed_log_with_partial_json() {
    // Real-world scenario: log file with truncated JSON
    let log_data = br#"
[2025-01-15 10:00:00] INFO {"event":"startup","pid":1234}
[2025-01-15 10:00:01] WARN {"event":"warning","message":"Low memory"
[2025-01-15 10:00:02] INFO {"event":"recovered"}
    "#;

    let fragments = JsonFragmentScanner::scan_fragments(log_data);

    // Count complete vs incomplete
    let complete_count = fragments.iter().filter(|f| f.is_complete()).count();
    let incomplete_count = fragments.iter().filter(|f| !f.is_complete()).count();

    // Should have some complete and some incomplete fragments
    assert!(
        complete_count >= 2,
        "Expected at least 2 complete fragments"
    );
    assert!(
        incomplete_count >= 1,
        "Expected at least 1 incomplete fragment"
    );
}

#[test]
fn test_config_file_with_comments_and_json() {
    // Configuration file with comments and JSON blocks
    let config = br#"
# Application Configuration
# Generated 2025-01-15

server_config = {"host": "localhost", "port": 8080, "ssl": false}

# Database settings
db_config = {"host": "db.local", "port": 5432, "name": "mydb", "pool_size": 10}

# End of config
    "#;

    let fragments = JsonFragmentScanner::scan_fragments(config);

    assert_eq!(fragments.len(), 2);
    for frag in fragments {
        assert!(frag.is_complete());
    }
}

#[test]
fn test_http_response_body() {
    // HTTP response with JSON body
    let http_response = b"HTTP/1.1 200 OK\r
Content-Type: application/json\r
Content-Length: 89\r
\r
{\"status\":\"success\",\"data\":{\"users\":[{\"id\":1,\"name\":\"Alice\"},{\"id\":2,\"name\":\"Bob\"}]}}";

    let fragments = JsonFragmentScanner::scan_fragments(http_response);

    assert_eq!(fragments.len(), 1);
    assert!(fragments[0].is_complete());
}

#[test]
fn test_nested_json_in_text() {
    // Text with embedded JSON at various depths
    let text = br#"
    The configuration is {"app": {"name": "MyApp", "version": "1.0"}} and
    the user data is {"user": {"id": 123, "preferences": {"theme": "dark"}}}
    which should be processed correctly.
    "#;

    let fragments = JsonFragmentScanner::scan_fragments(text);

    assert_eq!(fragments.len(), 2);
    for frag in fragments {
        assert!(frag.is_complete());
    }
}

#[test]
fn test_csv_with_json_fields() {
    // CSV file where some fields contain JSON
    let csv = br#"
id,name,metadata
1,Alice,{"age": 30, "city": "NYC"}
2,Bob,{"age": 25, "city": "LA"}
3,Charlie,{"age": 35, "city": "Chicago", "hobbies": ["reading", "gaming"]}
    "#;

    let fragments = JsonFragmentScanner::scan_fragments(csv);

    assert_eq!(fragments.len(), 3);
    for frag in fragments {
        assert!(frag.is_complete());
    }
}

#[test]
fn test_json_with_unusual_whitespace() {
    // JSON with tabs, newlines, and various whitespace
    let json = b"{
\t\"field1\"  :  \"value1\"  ,
\t\"field2\":
\t\t{
\t\t\t\"nested\": true
\t\t},
\t\"field3\"  :[  1 , 2 , 3  ]
}";

    let fragments = JsonFragmentScanner::scan_fragments(json);

    assert_eq!(fragments.len(), 1);
    assert!(fragments[0].is_complete());
}

#[test]
fn test_multiple_fragments_with_varied_spacing() {
    let data = br#"{"a":1}    {"b":2}


{"c":3}	{"d":4}"#;

    let fragments = JsonFragmentScanner::scan_fragments(data);

    assert_eq!(fragments.len(), 4);
    for frag in fragments {
        assert!(frag.is_complete());
    }
}

#[test]
fn test_position_tracking_in_large_mixed_content() {
    // Verify position tracking works correctly across large mixed content
    let prefix = b"Lorem ipsum dolor sit amet, consectetur adipiscing elit. ";
    let json1 = br#"{"first": 123}"#;
    let middle = b" Some more text here and there. ";
    let json2 = br#"{"second": 456}"#;
    let suffix = b" End of content.";

    let mut data = Vec::new();
    data.extend_from_slice(prefix);
    data.extend_from_slice(json1);
    data.extend_from_slice(middle);
    data.extend_from_slice(json2);
    data.extend_from_slice(suffix);

    let fragments = JsonFragmentScanner::scan_fragments(&data);

    assert_eq!(fragments.len(), 2);
    assert_eq!(fragments[0].start, prefix.len());
    assert_eq!(fragments[0].length, json1.len());
    assert_eq!(
        fragments[1].start,
        prefix.len() + json1.len() + middle.len()
    );
    assert_eq!(fragments[1].length, json2.len());
}
