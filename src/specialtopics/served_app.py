from .api import app
from .persistence import RankingPersistenceMiddleware


app.add_middleware(RankingPersistenceMiddleware)