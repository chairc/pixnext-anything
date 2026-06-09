"""SQLite结构化数据存储模块

管理图片元数据、语义文本的存储与查询。
"""
import sqlite3
import logging
from typing import List, Dict, Optional
from datetime import datetime

import config

logger = logging.getLogger(__name__)


class ImageDatabase:
    """
    图片信息SQLite数据库管理类
    """

    def __init__(self, db_path: str = None):
        self.db_path = db_path or config.DB_PATH
        self._conn = None
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        """
        获取数据库连接
        """
        if self._conn is None:
            self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
        return self._conn

    def _init_db(self):
        """
        初始化数据库表结构
        """
        conn = self._get_conn()
        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS {config.IMAGE_TABLE_NAME} (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_path TEXT UNIQUE NOT NULL,
                file_name TEXT NOT NULL,
                file_size INTEGER,
                image_resolution TEXT,
                file_md5 TEXT,
                semantic_text TEXT,
                path_status TEXT DEFAULT 'normal',
                create_time TEXT,
                update_time TEXT
            )
        """)
        conn.commit()
        logger.info("数据库初始化完成")

    def insert_image(self, metadata: Dict) -> Optional[int]:
        """
        插入一条图片记录

        Args:
            metadata: 包含file_path, file_name, file_size, image_resolution,
                     file_md5, semantic_text的字典

        Returns:
            插入记录的ID，若已存在返回None
        """
        conn = self._get_conn()
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        try:
            cursor = conn.execute(
                f"""
                INSERT INTO {config.IMAGE_TABLE_NAME}
                    (file_path, file_name, file_size, image_resolution, file_md5,
                     semantic_text, path_status, create_time, update_time)
                VALUES (?, ?, ?, ?, ?, ?, 'normal', ?, ?)
                """,
                (
                    metadata["file_path"],
                    metadata["file_name"],
                    metadata.get("file_size"),
                    metadata.get("image_resolution"),
                    metadata.get("file_md5"),
                    metadata.get("semantic_text", ""),
                    now,
                    now,
                ),
            )
            conn.commit()
            return cursor.lastrowid
        except sqlite3.IntegrityError:
            logger.debug(f"图片已存在，跳过: {metadata['file_path']}")
            return None

    def get_image_by_path(self, file_path: str) -> Optional[Dict]:
        """根据文件路径查询图片记录"""
        conn = self._get_conn()
        row = conn.execute(
            f"SELECT * FROM {config.IMAGE_TABLE_NAME} WHERE file_path = ?",
            (file_path,),
        ).fetchone()
        return dict(row) if row else None

    def get_image_by_id(self, image_id: int) -> Optional[Dict]:
        """根据ID查询图片记录"""
        conn = self._get_conn()
        row = conn.execute(
            f"SELECT * FROM {config.IMAGE_TABLE_NAME} WHERE id = ?",
            (image_id,),
        ).fetchone()
        return dict(row) if row else None

    def get_all_paths(self) -> set:
        """获取所有已入库的图片路径集合"""
        conn = self._get_conn()
        rows = conn.execute(
            f"SELECT file_path FROM {config.IMAGE_TABLE_NAME}"
        ).fetchall()
        return {row["file_path"] for row in rows}

    def get_all_images(self) -> List[Dict]:
        """获取所有图片记录"""
        conn = self._get_conn()
        rows = conn.execute(
            f"SELECT * FROM {config.IMAGE_TABLE_NAME} ORDER BY create_time DESC"
        ).fetchall()
        return [dict(row) for row in rows]

    def get_images_by_status(self, status: str) -> List[Dict]:
        """根据路径状态查询图片记录

        Args:
            status: 'normal' / 'path_error' / 'file_lost'
        """
        conn = self._get_conn()
        rows = conn.execute(
            f"SELECT * FROM {config.IMAGE_TABLE_NAME} WHERE path_status = ?",
            (status,),
        ).fetchall()
        return [dict(row) for row in rows]

    def update_path(self, image_id: int, new_path: str):
        """更新图片路径（路径修复时使用）"""
        conn = self._get_conn()
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn.execute(
            f"""
            UPDATE {config.IMAGE_TABLE_NAME}
            SET file_path = ?, path_status = 'normal', update_time = ?
            WHERE id = ?
            """,
            (new_path, now, image_id),
        )
        conn.commit()

    def update_path_status(self, image_id: int, status: str):
        """更新路径状态"""
        conn = self._get_conn()
        conn.execute(
            f"UPDATE {config.IMAGE_TABLE_NAME} SET path_status = ? WHERE id = ?",
            (status, image_id),
        )
        conn.commit()

    def update_semantic_text(self, image_id: int, semantic_text: str):
        """更新语义描述文本"""
        conn = self._get_conn()
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn.execute(
            f"""
            UPDATE {config.IMAGE_TABLE_NAME}
            SET semantic_text = ?, update_time = ?
            WHERE id = ?
            """,
            (semantic_text, now, image_id),
        )
        conn.commit()

    def get_images_by_ids(self, image_ids: List[int]) -> List[Dict]:
        """根据ID列表批量查询图片记录"""
        if not image_ids:
            return []
        conn = self._get_conn()
        placeholders = ",".join("?" * len(image_ids))
        rows = conn.execute(
            f"SELECT * FROM {config.IMAGE_TABLE_NAME} WHERE id IN ({placeholders})",
            image_ids,
        ).fetchall()
        return [dict(row) for row in rows]

    def delete_image(self, image_id: int):
        """删除一条图片记录"""
        conn = self._get_conn()
        conn.execute(
            f"DELETE FROM {config.IMAGE_TABLE_NAME} WHERE id = ?", (image_id,)
        )
        conn.commit()

    def clear_all(self):
        """清空所有图片记录"""
        conn = self._get_conn()
        conn.execute(f"DELETE FROM {config.IMAGE_TABLE_NAME}")
        conn.commit()

    def get_count(self) -> int:
        """获取图片总数"""
        conn = self._get_conn()
        row = conn.execute(f"SELECT COUNT(*) as cnt FROM {config.IMAGE_TABLE_NAME}").fetchone()
        return row["cnt"]

    def close(self):
        """关闭数据库连接"""
        if self._conn:
            self._conn.close()
            self._conn = None
