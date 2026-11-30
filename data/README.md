# Local dataset

Run `python -m src.inspect_dataset` from the project root. The official BEIR archive is downloaded here and extracted to `fiqa/`. The corpus, queries, three split qrels and archive are ignored by Git. Set `--data-dir /another/path` to use another parent directory; the loader appends `/fiqa`.

Existing data is reused. For incomplete local data, inspect the error and repair the indicated files; the loader will not overwrite an existing directory automatically. See [dataset documentation](../docs/DATASET.md) for schema, validation and licensing links.
