from pathlib import Path

import pyarrow.parquet as pq

from text_inference.storage import get_shards, read_parquet, write_parquet


def test_read_write_parquet():
    tmp_path = Path("test.parquet")
    try:
        read_parquet(tmp_path)
    except Exception:     
        rows = [{"id": "1", "text": "test note", "embedding": [0.1, 0.2]}]
        write_parquet(rows, tmp_path)
        assert tmp_path.exists(), "write_parquet didn't create the output file"
        assert pq.read_table(tmp_path).to_pylist() == rows, "write_parquet wrote a wrong content"
        
        assert read_parquet(tmp_path) == rows, "read_parquet read a wrong content"
        tmp_path.unlink(missing_ok=True)
        return

    assert False, "read_parquet must throw an exception provided with a nonexistent path"



def test_data_storage(data_dir: Path | str="data/shards"):
    data_dir = Path(data_dir)
    assert data_dir.exists(), f"Data directory {data_dir} doesn't exist"

    gazeta_paths = list(data_dir.glob("gazeta*"))
    assert gazeta_paths, "gazeta dataset is missing"

    ag_news_paths = list(data_dir.glob("ag_news*"))
    assert ag_news_paths, "ag_news dataset is missing"

    amazon_polarity_paths = list(data_dir.glob("amazon_polarity*"))
    assert amazon_polarity_paths, "amazon_polarity dataset is missing"

    data = read_parquet(gazeta_paths[0])
    assert data, "dataset contains empty data"
    for item in ["id", "source", "text"]:
        assert item in data[0], f"missing key: {item}"
        assert len(data) == 5000
    
def test_get_shards():
    shards = get_shards("data/shards")
    assert len(shards) > 0
    assert Path(shards[0]) == Path("data/shards/ag_news_00000.parquet")

    try:
        get_shards("some_dir")
    except Exception:
        return

    assert False, "get_shards must throw an exception with a nonexistent directory"