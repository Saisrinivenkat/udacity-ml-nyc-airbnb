#!/usr/bin/env python
"""Download a W&B artifact, perform basic cleaning, and log the result."""

import argparse
import logging

import pandas as pd
import wandb


logging.basicConfig(level=logging.INFO, format="%(asctime)-15s %(message)s")
logger = logging.getLogger()


def go(args):
    run = wandb.init(job_type="basic_cleaning")
    run.config.update(args)

    # Download input artifact. This will also log that this script is using this
    # particular version of the artifact.
    artifact_local_path = run.use_artifact(args.input_artifact).file()

    logger.info(f"Loading {args.input_artifact}")
    df = pd.read_csv(artifact_local_path)
    logger.info(f"Loaded {len(df)} rows")

    # Keep prices inside [min_price, max_price]. Missing values are intentionally kept:
    # they are handled in the inference pipeline.
    logger.info(f"Filtering prices to [{args.min_price}, {args.max_price}]")
    idx = df["price"].between(args.min_price, args.max_price)
    df = df[idx].copy()
    logger.info(f"{len(df)} rows remain after filtering")

    logger.info("Converting last_review to datetime")
    df["last_review"] = pd.to_datetime(df["last_review"])

    # Drop rows outside the NYC geolocation boundaries
    idx = df["longitude"].between(-74.25, -73.50) & df["latitude"].between(40.5, 41.2)
    df = df[idx].copy()

    logger.info("Saving clean_sample.csv")
    df.to_csv("clean_sample.csv", index=False)

    logger.info(f"Uploading {args.output_artifact} to Weights & Biases")
    artifact = wandb.Artifact(
        args.output_artifact,
        type=args.output_type,
        description=args.output_description,
    )
    artifact.add_file("clean_sample.csv")
    run.log_artifact(artifact)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Perform basic data cleaning")

    parser.add_argument(
        "--input_artifact",
        type=str,
        help="Fully qualified W&B name of the raw input artifact, e.g. sample.csv:latest",
        required=True,
    )
    parser.add_argument(
        "--output_artifact",
        type=str,
        help="Name for the cleaned output artifact, e.g. clean_sample.csv",
        required=True,
    )
    parser.add_argument(
        "--output_type",
        type=str,
        help="Type of the output artifact, e.g. clean_sample",
        required=True,
    )
    parser.add_argument(
        "--output_description",
        type=str,
        help="Description of the output artifact",
        required=True,
    )
    parser.add_argument(
        "--min_price",
        type=float,
        help="Lowest price (inclusive) to keep",
        required=True,
    )
    parser.add_argument(
        "--max_price",
        type=float,
        help="Highest price (inclusive) to keep",
        required=True,
    )

    args = parser.parse_args()
    go(args)
