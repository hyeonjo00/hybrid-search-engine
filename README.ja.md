# ハイブリッド検索エンジン

このプロジェクトは、疎なキーワード検索と密な意味検索を組み合わせた Python ベースのハイブリッド検索エンジンです。CLI デモ、FastAPI サーバー、検索設定を調整できるブラウザー UI を含みます。

![ハイブリッド検索 UI](docs/screenshots/hybrid-search-ui.png)

## ドキュメント

- [English README](README.md)
- [한국어 README](README.ko.md)
- [English Technical Whitepaper](docs/whitepaper.en.md)
- [한국어 기술백서](docs/whitepaper.ko.md)

## 主な機能

- TF-IDF または Okapi BM25 によるキーワード検索
- `sentence-transformers/all-MiniLM-L6-v2` による意味検索
- 重み付きスコア結合または Reciprocal Rank Fusion(RRF)
- `alpha` によるキーワードスコアと意味スコアの比率調整
- 意味モデルのロード失敗時のキーワード検索フォールバック
- 文書重複除去オプションと埋め込みキャッシュの整合性検証
- FastAPI 検索 API と静的 Web UI

## プロジェクト構成

```text
preprocess.py        テキスト正規化とトークン準備
keyword_search.py    TF-IDF キーワード検索
bm25_search.py       Okapi BM25 キーワード検索
semantic_search.py   意味検索、モデルロード、埋め込みキャッシュ
hybrid_search.py     ハイブリッドランキング、融合方式、フォールバック
main.py              CLI デモ
server.py            FastAPI サーバーと検索 API
static/index.html    ブラウザー UI
tests/               テスト
docs/                スクリーンショットと技術白書
```

## インストール

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

意味検索モデルは初回実行時にダウンロードされる場合があります。オフライン環境では、ローカルキャッシュまたはローカルモデルパスの設定が必要です。

## 実行方法

CLI デモ:

```bash
python main.py
```

FastAPI Web UI:

```bash
python -m uvicorn server:app --host 127.0.0.1 --port 8000 --reload
```

ブラウザーで `http://127.0.0.1:8000` を開きます。

テスト:

```bash
pytest
```

## API 例

`POST /api/search`

```json
{
  "query": "vector embeddings for text",
  "corpus": ["Sentence transformers produce dense vector embeddings."],
  "alpha": 0.5,
  "keyword_backend": "tfidf",
  "fusion_method": "weighted_score",
  "top_k": 5
}
```

`keyword_backend` は `tfidf` と `bm25`、`fusion_method` は `weighted_score` と `rrf` をサポートします。
