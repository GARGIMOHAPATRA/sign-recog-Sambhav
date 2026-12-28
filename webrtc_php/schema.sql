-- Import into XAMPP phpMyAdmin (creates database sambhav_isl)
CREATE DATABASE IF NOT EXISTS sambhav_isl CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE sambhav_isl;

CREATE TABLE IF NOT EXISTS webrtc_signals (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    room_id VARCHAR(64) NOT NULL,
    sender_id VARCHAR(64) NOT NULL,
    msg_type VARCHAR(24) NOT NULL,       -- offer | answer | candidate | leave
    payload MEDIUMTEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_room_id (room_id, id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS sign_captions (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    room_id VARCHAR(64) NOT NULL,
    sender_id VARCHAR(64) NOT NULL,
    sign_label VARCHAR(120) NOT NULL,
    confidence FLOAT NOT NULL DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_room_created (room_id, created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
