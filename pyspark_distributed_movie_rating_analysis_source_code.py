#!/usr/bin/env python3
"""
DCCS 410 Bigdata Distributed Processing System - Final Project
Distributed Movie Rating Analysis with PySpark
Author: ZHANG ZHENG (Student ID: 2023270677)
GitHub: https://github.com/wmrnpcxhwm-design/DCCS410-PySpark-MovieLens-Analysis
"""

import argparse
import os
import time
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, IntegerType, LongType, StringType


def get_ratings_schema() -> StructType:
    """Explicit schema for MovieLens-100K u.data (single-pass CSV scan)."""
    return StructType([
        StructField("user_id", IntegerType(), nullable=False),
        StructField("movie_id", IntegerType(), nullable=False),
        StructField("rating", IntegerType(), nullable=False),
        StructField("timestamp", LongType(), nullable=False),
    ])


def get_movies_schema() -> StructType:
    """Explicit schema for MovieLens-100K u.item (movie_id and movie_title)."""
    return StructType([
        StructField("movie_id", IntegerType(), nullable=False),
        StructField("movie_title", StringType(), nullable=False),
    ])


def create_spark_session(app_name: str, shuffle_partitions: int) -> SparkSession:
    """Initialize SparkSession with configurable shuffle partitions for cluster portability."""
    spark = (
        SparkSession.builder
        .appName(app_name)
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def load_and_clean_data(
    spark: SparkSession,
    ratings_path: str,
    movies_path: str,
) -> tuple[DataFrame, DataFrame, int]:
    """
    Stage 1 & 2: Schema-enforced ingestion, narrow transformations, and in-memory caching.
    """
    raw_ratings_df = (
        spark.read
        .option("sep", "\t")
        .schema(get_ratings_schema())
        .csv(ratings_path)
    )

    # Pipelined narrow transformations (no network shuffle)
    cleaned_df = (
        raw_ratings_df
        .dropna()
        .filter(
            (F.col("rating") >= 1)
            & (F.col("rating") <= 5)
            & (F.col("user_id") > 0)
            & (F.col("movie_id") > 0)
            & (F.col("timestamp") > 0)
        )
        .withColumn("rating_date", F.to_date(F.from_unixtime("timestamp")))
        .withColumn("rating_year", F.year(F.from_unixtime("timestamp")))
    )

    # Persist cleaned partitions in memory for 3 downstream analytical branches
    cleaned_df.cache()
    valid_rating_count = cleaned_df.count()  # Materialize cache

    movies_df = (
        spark.read
        .option("sep", "|")
        .option("encoding", "ISO-8859-1")
        .schema(get_movies_schema())
        .csv(movies_path)
        .dropna()
    )

    return cleaned_df, movies_df, valid_rating_count


def run_distributed_aggregations(
    cleaned_df: DataFrame,
    movies_df: DataFrame,
    min_reviews: int = 20,
) -> tuple[DataFrame, DataFrame, DataFrame, DataFrame]:
    """
    Stage 3: Three parallel wide-transformation branches + broadcast join.
    """
    # Branch 1: Movie-level aggregation (avg, count, stddev, min, max)
    movie_agg_df = cleaned_df.groupBy("movie_id").agg(
        F.round(F.avg("rating"), 4).alias("avg_rating"),
        F.count("rating").alias("review_count"),
        F.round(F.stddev("rating"), 4).alias("rating_stddev"),
        F.min("rating").alias("min_rating"),
        F.max("rating").alias("max_rating"),
    )

    # Broadcast compact metadata table (1,682 rows) to eliminate join shuffle
    movie_stats_df = movie_agg_df.join(
        F.broadcast(movies_df), on="movie_id", how="left"
    ).select(
        "movie_id",
        "movie_title",
        "avg_rating",
        "review_count",
        "rating_stddev",
        "min_rating",
        "max_rating",
    )

    # Filter low-review movies to prevent small-sample ranking bias
    qualified_movies_df = (
        movie_stats_df
        .filter(F.col("review_count") >= min_reviews)
        .orderBy(F.desc("avg_rating"), F.desc("review_count"))
    )

    popular_movies_df = movie_stats_df.orderBy(
        F.desc("review_count"), F.desc("avg_rating")
    )

    # Branch 2: User-level aggregation (avg, count, stddev, min, max)
    user_stats_df = (
        cleaned_df.groupBy("user_id")
        .agg(
            F.count("rating").alias("rating_count"),
            F.round(F.avg("rating"), 4).alias("avg_rating"),
            F.round(F.stddev("rating"), 4).alias("rating_stddev"),
            F.min("rating").alias("min_rating"),
            F.max("rating").alias("max_rating"),
        )
        .orderBy(F.desc("rating_count"), F.asc("user_id"))
    )

    # Branch 3: Global 1-5 star rating distribution
    total_ratings = cleaned_df.count()
    rating_dist_df = (
        cleaned_df.groupBy("rating")
        .agg(F.count("rating").alias("record_count"))
        .withColumn(
            "percentage_share",
            F.round((F.col("record_count") / F.lit(total_ratings)) * 100.0, 2),
        )
        .orderBy(F.asc("rating"))
    )

    return qualified_movies_df, popular_movies_df, user_stats_df, rating_dist_df


def save_csv_output(df: DataFrame, output_dir: str, subdir_name: str) -> None:
    """Stage 4: Persist aggregated DataFrame as CSV."""
    target_path = os.path.join(output_dir, subdir_name)
    df.coalesce(1).write.mode("overwrite").option("header", "true").csv(target_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DCCS 410 PySpark Distributed Movie Rating Analysis (MovieLens-100K)"
    )
    parser.add_argument(
        "--input",
        type=str,
        default="data/ml-100k/u.data",
        help="Input URI/path for ratings file u.data (default: data/ml-100k/u.data)",
    )
    parser.add_argument(
        "--movies",
        type=str,
        default="data/ml-100k/u.item",
        help="Input URI/path for movies metadata file u.item (default: data/ml-100k/u.item)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output/results",
        help="Output directory URI/path for CSV results (default: output/results)",
    )
    parser.add_argument(
        "--min-reviews",
        type=int,
        default=20,
        help="Minimum review threshold for qualified rankings (default: 20)",
    )
    parser.add_argument(
        "--shuffle-partitions",
        type=int,
        default=8,
        help="Number of Spark SQL shuffle partitions (default: 8)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t_total_start = time.time()

    spark = create_spark_session(
        app_name="DCCS410-PySpark-MovieLens-Analysis",
        shuffle_partitions=args.shuffle_partitions,
    )

    try:
        # Stage 1 & 2: Data Loading & Cleaning
        t_clean_start = time.time()
        cleaned_df, movies_df, valid_count = load_and_clean_data(
            spark, args.input, args.movies
        )
        t_clean_elapsed = time.time() - t_clean_start

        # Stage 3: Distributed Aggregation & Plan Verification
        t_agg_start = time.time()
        (
            qualified_movies_df,
            popular_movies_df,
            user_stats_df,
            rating_dist_df,
        ) = run_distributed_aggregations(
            cleaned_df, movies_df, min_reviews=args.min_reviews
        )

        print("\n=== Physical Execution Plan Verification ===")
        qualified_movies_df.explain(mode="simple")

        total_movies = movies_df.count()
        total_users = user_stats_df.count()
        qualified_count = qualified_movies_df.count()
        global_mean = cleaned_df.agg(F.round(F.avg("rating"), 4)).collect()[0][0]

        print("\n=== Dataset & Summary Metrics ===")
        print(f"Valid Ratings     : {valid_count:,}")
        print(f"Distinct Movies   : {total_movies:,}")
        print(f"Distinct Users    : {total_users:,}")
        print(f"Qualified Movies  : {qualified_count:,} (review_count >= {args.min_reviews})")
        print(f"Global Mean Rating: {global_mean}")

        print("\n=== Global Rating Distribution (1 to 5 Stars) ===")
        rating_dist_df.show(truncate=False)

        print(f"\n=== Top 10 Qualified Movies (review_count >= {args.min_reviews}) ===")
        qualified_movies_df.show(10, truncate=False)

        print("\n=== Top 5 Popular Movies & Most Active Users ===")
        popular_movies_df.show(5, truncate=False)
        user_stats_df.show(5, truncate=False)
        t_agg_elapsed = time.time() - t_agg_start

        # Stage 4: CSV Result Persistence
        t_save_start = time.time()
        os.makedirs(args.output, exist_ok=True)
        save_csv_output(qualified_movies_df, args.output, "qualified_movies")
        save_csv_output(popular_movies_df, args.output, "popular_movies")
        save_csv_output(user_stats_df, args.output, "user_stats")
        save_csv_output(rating_dist_df, args.output, "rating_distribution")
        t_save_elapsed = time.time() - t_save_start

        cleaned_df.unpersist()
        t_total_elapsed = time.time() - t_total_start

        print("\n=== Pipeline Runtime Breakdown ===")
        print(f"Data Loading & Cleaning      : {t_clean_elapsed:.4f} s")
        print(f"Distributed Aggregation & Plan: {t_agg_elapsed:.4f} s")
        print(f"CSV Result Persistence       : {t_save_elapsed:.4f} s")
        print(f"Total End-to-End Runtime     : {t_total_elapsed:.4f} s")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()