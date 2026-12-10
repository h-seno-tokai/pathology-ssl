"""pytest の共通設定．

- 学習・評価の設定の読み込み（``pathssl.train.config``）は，同じ場所の ``base.local.yaml``（実行環境ごとのパスなど，追跡しない）を重ねない
  （``PATHSSL_NO_LOCAL_CONFIG=1``．試験の結果を実行環境の設定によらずそろえる）．
- 印: ``network``（外部のサーバーに接続する．既定では飛ばし，``--run-network`` で実行），``gpu``（CUDA が要る．
  CUDA がなければ飛ばす），``slow``（時間がかかる），``dist``（複数のプロセスを立てる）．``slow`` と ``dist`` は既定でも実行し，
  ``-m "not slow"`` などで外せる．
- ``eval_golden``: 評価の回帰の基準（``tests/support/eval_golden.py``）と比べる試験．値をスレッドの数によらずそろえるため，
  torch のスレッドを 1 つにして回す．
- ``--require-capi-public``: CAPI の公開コードとの照合の試験を，公開コードが無いときに飛ばさず失敗にする．
"""

import os

import pytest

NO_LOCAL_ENV = "PATHSSL_NO_LOCAL_CONFIG"
_saved_env: list = []


def pytest_addoption(parser):
    parser.addoption("--run-network", action="store_true", default=False, help="ネットワークに接続するテストも実行する")
    parser.addoption("--require-capi-public", action="store_true", default=False,
                     help="CAPI の公開コードとの照合（PATHSSL_CAPI_PUBLIC）が無ければ失敗にする（既定は飛ばす）")


def pytest_configure(config):
    config.addinivalue_line("markers", "network: 外部のサーバーに接続するテスト（--run-network を付けたときだけ実行する）")
    config.addinivalue_line("markers", "gpu: CUDA が要るテスト（CUDA がなければ飛ばす）")
    config.addinivalue_line("markers", "slow: 時間がかかるテスト（既定でも実行する．-m \"not slow\" で外す）")
    config.addinivalue_line("markers", "dist: 複数のプロセスを立てるテスト（既定でも実行する．-m \"not dist\" で外す）")
    config.addinivalue_line("markers", "eval_golden: 評価の回帰の基準と比べる試験（torch のスレッドを 1 つにして回す）")
    # 収集の時に設定を読む試験もあるので，fixture でなくここで立てる（子のプロセスにも渡る）
    _saved_env.append(os.environ.get(NO_LOCAL_ENV))
    os.environ[NO_LOCAL_ENV] = "1"


def pytest_unconfigure(config):
    if _saved_env:
        old = _saved_env.pop()
        if old is None:
            os.environ.pop(NO_LOCAL_ENV, None)
        else:
            os.environ[NO_LOCAL_ENV] = old


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--run-network"):
        skip = pytest.mark.skip(reason="ネットワークのテスト（--run-network で実行）")
        for item in items:
            if "network" in item.keywords:
                item.add_marker(skip)
    gpu = [item for item in items if item.get_closest_marker("gpu") is not None]
    if gpu:
        import torch

        if not torch.cuda.is_available():
            skip = pytest.mark.skip(reason="GPU が要る")
            for item in gpu:
                item.add_marker(skip)


# --------------------------------------------------------------------------- パイプラインの試験で共有する合成データ（セッションに 1 度だけ作る）


@pytest.fixture(scope="session")
def server():
    """合成した SVS を（GCS 風に）配るローカルのサーバー．"""
    from tests.data.support.gcs_server import GcsLikeServer

    with GcsLikeServer({}) as srv:
        yield srv


@pytest.fixture(scope="session")
def pristine(server, tmp_path_factory):
    """6 枚（2 プロジェクト．0 と 3 番がホールドアウト）の合成データと，plan の結果．"""
    from tests.data.support.pipeline_fixtures import build_dataset

    return build_dataset(tmp_path_factory.mktemp("pristine"), server, n_slides=6)


@pytest.fixture(scope="session")
def full_run(pristine, tmp_path_factory):
    """``pristine`` を最後まで実行した作業ディレクトリ（3 バッチ）．読むだけで，変更しない．"""
    from pathssl.data.commands import run
    from tests.data.support.pipeline_fixtures import BATCH2, clone_world

    world = clone_world(pristine, tmp_path_factory.mktemp("full"), BATCH2)
    rc = run.main(world.args())
    return world, rc


@pytest.fixture(autouse=True)
def _eval_golden_threads(request):
    """印 eval_golden の試験は torch のスレッドを 1 つにする（評価の回帰の基準の値をスレッドの数によらずそろえる）．"""
    if request.node.get_closest_marker("eval_golden") is None:
        yield
        return
    import torch

    n = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(n)
