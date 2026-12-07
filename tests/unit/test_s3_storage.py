from prisehat_green.storage.s3 import S3Storage


class FakeBody:
    def read(self) -> bytes:
        return b"data"


class FakeS3:
    def __init__(self) -> None:
        self.objects = {}

    def put_object(self, **kwargs) -> None:
        self.objects[kwargs["Key"]] = kwargs["Body"]

    def get_object(self, **kwargs) -> dict:
        return {"Body": FakeBody()}

    def head_object(self, **kwargs) -> None:
        if kwargs["Key"] not in self.objects:
            raise KeyError()

    def list_objects_v2(self, **kwargs) -> dict:
        return {"CommonPrefixes": [{"Prefix": "id-a/"}]}


def test_s3_storage(monkeypatch) -> None:
    fake = FakeS3()
    monkeypatch.setattr("prisehat_green.storage.s3.boto3.client", lambda **kwargs: fake)
    storage = S3Storage()
    storage.save("id", "file", b"data")
    assert storage.read("id", "file") == b"data"
    assert storage.exists("id", "file") is True
    assert storage.list_ids() == ["id-a"]
