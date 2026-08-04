import argparse
import json
from pathlib import Path

DATASET = "devdope/900k-spotify"
FEATURE_COLS = ["Artist(s)", "song", "text", "emotion", "Genre", "Key", "Energy", "Danceability", "Positiveness", "Acousticness", "Instrumentalness"]
GENRE_GROUPS = [{"rock", "metal", "heavy metal", "alternative", "punk", "grunge"}, {"hip hop", "rap", "trap", "r&b", "soul"}, {"pop", "dance", "electronic", "edm"}, {"country", "folk", "bluegrass"}, {"classical", "opera", "instrumental"}, {"jazz", "blues", "funk"}]
PROFILE_COLS = ["Energy", "Danceability", "Positiveness", "Acousticness", "Instrumentalness"]


def build_features(df):
    def col(name):
        return df[name].fillna("").astype(str) if name in df else ""

    return (
        col("song") + " " + col("Artist(s)") * 2 + " " + col("text") * 3 + " "
        + "genre_" + col("Genre") * 5 + " emotion_" + col("emotion") * 5
        + " key_" + col("Key") * 2 + " energy_" + col("Energy")
        + " dance_" + col("Danceability") + " positive_" + col("Positiveness")
        + " acoustic_" + col("Acousticness") + " instrumental_" + col("Instrumentalness")
    )


def find_file(folder):
    files = [p for p in Path(folder).rglob("*") if p.suffix.lower() in {".csv", ".json", ".jsonl"}]
    if not files:
        raise FileNotFoundError(f"Nenhum CSV/JSON encontrado em {folder}")
    csvs = [p for p in files if p.suffix.lower() == ".csv"]
    return max(csvs or files, key=lambda p: p.stat().st_size)


def read_data(path, limit):
    import pandas as pd

    suffix = path.suffix.lower()
    if suffix == ".csv":
        cols = ["Artist(s)", "song", "text"]
        return pd.read_csv(path, nrows=limit, usecols=lambda c: c in cols, low_memory=False)
    try:
        return pd.read_json(path, lines=suffix == ".jsonl")
    except ValueError:
        records = json.loads(path.read_text(encoding="utf-8"))
        return pd.DataFrame(records[:limit])


def train(path, limit, output):
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer

    df = read_data(path, limit).head(limit)
    required = {"Artist(s)", "song", "text"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Colunas ausentes: {', '.join(sorted(missing))}")
    df = df.dropna(subset=["song", "text"]).drop_duplicates(subset=["Artist(s)", "song"])
    artist = df["Artist(s)"].fillna("").astype(str)
    df["features"] = artist + " " + df["song"].astype(str) + " " + df["text"].astype(str)
    vectorizer = TfidfVectorizer(max_features=30_000, min_df=2, stop_words="english", dtype="float32")
    matrix = vectorizer.fit_transform(df["features"])
    joblib.dump({"df": df.drop(columns="features"), "vectorizer": vectorizer, "matrix": matrix}, output)
    print(f"Modelo salvo em {output} ({len(df)} músicas)")


def train_all(path, batch, folder):
    import joblib
    import pandas as pd
    from sklearn.feature_extraction.text import HashingVectorizer

    folder.mkdir(exist_ok=True)
    cols = FEATURE_COLS
    for n, df in enumerate(pd.read_csv(path, usecols=lambda c: c in cols, chunksize=batch, low_memory=False)):
        df = df.dropna(subset=["song", "text"]).drop_duplicates(subset=["Artist(s)", "song"])
        text = build_features(df)
        vectorizer = HashingVectorizer(n_features=2**18, alternate_sign=False, norm="l2", stop_words="english")
        matrix = vectorizer.transform(text)
        joblib.dump({"df": df, "vectorizer": vectorizer, "matrix": matrix}, folder / f"part-{n:04}.joblib")
        print(f"Lote {n + 1}: {len(df)} músicas")


def recommend(model_path, query, count, artist=None):
    import joblib
    import pandas as pd
    import re
    from difflib import SequenceMatcher
    from sklearn.metrics.pairwise import cosine_similarity

    if model_path.is_dir():
        hits = []
        needle = re.sub(r"[^a-z0-9]", "", query.lower())
        source_found = False
        source_genre = None
        source_family = set()
        exact_genre_available = False
        source_row = None
        parts = sorted(model_path.glob("part-*.joblib"))
        search = query
        for part in parts:
            model = joblib.load(part)
            rows = model["df"]
            normalized = rows["song"].astype(str).str.lower().map(lambda x: re.sub(r"[^a-z0-9]", "", x))
            exact = rows[normalized == needle]
            if artist:
                artist_key = re.sub(r"[^a-z0-9]", "", artist.lower())
                exact = exact[exact["Artist(s)"].astype(str).str.lower().map(lambda x: artist_key in re.sub(r"[^a-z0-9]", "", x))]
                if exact.empty:
                    candidates = rows[rows["Artist(s)"].astype(str).str.lower().map(lambda x: artist_key in re.sub(r"[^a-z0-9]", "", x))]
                    if not candidates.empty:
                        row = max(candidates.itertuples(), key=lambda r: SequenceMatcher(None, needle, re.sub(r"[^a-z0-9]", "", str(r.song).lower())).ratio())
                        if SequenceMatcher(None, needle, re.sub(r"[^a-z0-9]", "", str(row.song).lower())).ratio() >= 0.6:
                            exact = rows.loc[[row.Index]]
            if exact.empty and needle and not artist:
                exact = rows[normalized.str.contains(needle, regex=False)]
            if not source_found and not exact.empty:
                source_found = True
                source_row = exact.iloc[0]
                context = exact.iloc[[0]].copy()
                context["song"] = ""
                context["Artist(s)"] = ""
                search = build_features(context).iloc[0]
                source_genre = {x.strip().lower() for x in str(exact.iloc[0].get("Genre", "")).split(",")}
                source_family = set(source_genre)
                for group in GENRE_GROUPS:
                    if source_genre & group:
                        source_family |= group
        if source_genre:
            for part in parts:
                genres = joblib.load(part)["df"]["Genre"].fillna("").astype(str).str.lower()
                if genres.map(lambda x: bool(source_genre & {v.strip() for v in x.split(",")})).any():
                    exact_genre_available = True
        if artist and not source_found:
            print("Música base não encontrada para esse artista.")
            return
        for part in parts:
            model = joblib.load(part)
            rows = model["df"]
            matrix = model["matrix"]
            if source_genre and "Genre" in rows:
                allowed = source_genre if exact_genre_available else source_family
                keep = rows["Genre"].fillna("").astype(str).str.lower().map(lambda x: bool(allowed & {v.strip() for v in x.split(",")})).to_numpy()
                rows = rows[keep].reset_index(drop=True)
                matrix = matrix[keep]
                if rows.empty:
                    continue
            scores = cosine_similarity(model["vectorizer"].transform([search]), matrix).ravel()
            if source_row is not None:
                target = rows[PROFILE_COLS].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy()
                origin = source_row[PROFILE_COLS].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy()
                profile = 1 - abs(target - origin).mean(axis=1) / 100
                scores = scores * 0.65 + profile * 0.35
            for i in scores.argsort()[::-1]:
                title = re.sub(r"[^a-z0-9]", "", str(rows.iloc[i]["song"]).lower())
                if scores[i] > 0 and (not needle or needle not in title):
                    hits.append((scores[i], rows.iloc[i]))
        unique = {}
        for score, row in sorted(hits, key=lambda x: x[0], reverse=True):
            title = re.sub(r"[^a-z0-9]", "", str(row["song"]).lower())
            unique.setdefault(title, (score, row))
        selected = []
        artists = {}
        for score, row in unique.values():
            key = str(row["Artist(s)"]).lower()
            if artists.get(key, 0) >= 2:
                continue
            selected.append((score, row))
            artists[key] = artists.get(key, 0) + 1
            if len(selected) == count:
                break
        for score, row in selected:
            print(f"{row['Artist(s)']} — {row['song']} ({score:.3f})")
        if not hits:
            print("Nenhuma música relacionada encontrada.")
        return
    model = joblib.load(model_path)
    df, vectorizer, matrix = model["df"], model["vectorizer"], model["matrix"]
    scores = cosine_similarity(vectorizer.transform([query]), matrix).ravel()
    indexes = scores.argsort()[::-1][:count]
    for i in indexes:
        print(f"{df.iloc[i]['Artist(s)']} — {df.iloc[i]['song']} ({scores[i]:.3f})")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("train")
    fit.add_argument("--data", type=Path)
    fit.add_argument("--limit", type=int, default=10_000)
    fit.add_argument("--output", type=Path, default=Path("model.joblib"))
    fit.add_argument("--all", action="store_true")
    fit.add_argument("--folder", type=Path, default=Path("models"))
    rec = sub.add_parser("recommend")
    rec.add_argument("query")
    rec.add_argument("--model", type=Path, default=Path("model.joblib"))
    rec.add_argument("--folder", type=Path)
    rec.add_argument("--count", type=int, default=10)
    rec.add_argument("--artist")
    args = parser.parse_args()
    if args.command == "train":
        if args.limit > 25_000:
            parser.error("--limit não pode passar de 25000 para proteger a máquina")
        if args.data:
            path = args.data
        else:
            import kagglehub
            path = find_file(kagglehub.dataset_download(DATASET))
        if args.all:
            train_all(path, 10_000, args.folder)
        else:
            train(path, args.limit, args.output)
    else:
        recommend(args.folder or args.model, args.query, args.count, args.artist)


if __name__ == "__main__":
    main()
