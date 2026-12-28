<?php
header('Content-Type: application/json; charset=utf-8');
require_once __DIR__ . '/config.php';

$action = $_GET['action'] ?? '';

try {
    $db = get_db();

    if ($action === 'send') {
        $body = json_decode(file_get_contents('php://input'), true) ?? [];
        $room = substr(trim($body['room_id'] ?? ''), 0, 64);
        $sender = substr(trim($body['sender_id'] ?? ''), 0, 64);
        $type = substr(trim($body['msg_type'] ?? ''), 0, 24);
        $payload = json_encode($body['payload'] ?? null);

        if ($room === '' || $sender === '' || $type === '') {
            http_response_code(400);
            echo json_encode(['error' => 'missing_fields']);
            exit;
        }
        $stmt = $db->prepare(
            'INSERT INTO webrtc_signals (room_id, sender_id, msg_type, payload) VALUES (?, ?, ?, ?)'
        );
        $stmt->execute([$room, $sender, $type, $payload]);
        echo json_encode(['ok' => true, 'id' => (int)$db->lastInsertId()]);
        exit;
    }

    if ($action === 'poll') {
        $room = substr(trim($_GET['room_id'] ?? ''), 0, 64);
        $sender = substr(trim($_GET['sender_id'] ?? ''), 0, 64);
        $afterId = (int)($_GET['after_id'] ?? 0);

        $stmt = $db->prepare(
            'SELECT id, sender_id, msg_type, payload FROM webrtc_signals
             WHERE room_id = ? AND id > ? AND sender_id <> ?
             ORDER BY id ASC LIMIT 50'
        );
        $stmt->execute([$room, $afterId, $sender]);
        $rows = $stmt->fetchAll();
        foreach ($rows as &$r) {
            $r['id'] = (int)$r['id'];
            $r['payload'] = json_decode($r['payload'], true);
        }
        echo json_encode(['ok' => true, 'messages' => $rows]);
        exit;
    }

    if ($action === 'clear_room') {
        $body = json_decode(file_get_contents('php://input'), true) ?? [];
        $room = substr(trim($body['room_id'] ?? ''), 0, 64);
        if ($room !== '') {
            $stmt = $db->prepare('DELETE FROM webrtc_signals WHERE room_id = ?');
            $stmt->execute([$room]);
        }
        echo json_encode(['ok' => true]);
        exit;
    }

    if ($action === 'save_caption') {
        $body = json_decode(file_get_contents('php://input'), true) ?? [];
        $room = substr(trim($body['room_id'] ?? 'default'), 0, 64);
        $sender = substr(trim($body['sender_id'] ?? ''), 0, 64);
        $label = substr(trim($body['sign_label'] ?? ''), 0, 120);
        $conf = (float)($body['confidence'] ?? 0);
        if ($label === '') {
            echo json_encode(['ok' => false]);
            exit;
        }
        $stmt = $db->prepare(
            'INSERT INTO sign_captions (room_id, sender_id, sign_label, confidence) VALUES (?, ?, ?, ?)'
        );
        $stmt->execute([$room, $sender, $label, $conf]);
        echo json_encode(['ok' => true, 'id' => (int)$db->lastInsertId()]);
        exit;
    }

    if ($action === 'captions') {
        $room = substr(trim($_GET['room_id'] ?? 'default'), 0, 64);
        $stmt = $db->prepare(
            'SELECT sender_id, sign_label, confidence, created_at FROM sign_captions
             WHERE room_id = ? ORDER BY id DESC LIMIT 40'
        );
        $stmt->execute([$room]);
        echo json_encode(['ok' => true, 'captions' => array_reverse($stmt->fetchAll())]);
        exit;
    }

    http_response_code(400);
    echo json_encode(['error' => 'unknown_action']);
} catch (Throwable $e) {
    http_response_code(500);
    echo json_encode(['error' => 'db_error', 'detail' => $e->getMessage()]);
}
