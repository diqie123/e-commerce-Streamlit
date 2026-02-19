from __future__ import annotations

import os

os.environ.setdefault("SETUPTOOLS_USE_DISTUTILS", "local")

import io
import re
import zipfile
from http.cookiejar import CookieJar
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import HTTPCookieProcessor, Request, build_opener
import pandas as pd
import streamlit as st

DATASET_NAME = "E-Commerce Public Dataset"
GOOGLE_DRIVE_VIEW_URL = "https://drive.google.com/file/d/1MsAjPM7oKtVfJL_wRp1qmCajtSG1mdcK/view"


def _extract_google_drive_file_id(view_url: str) -> str:
    match = re.search(r"/d/([A-Za-z0-9_-]{10,})", view_url)
    if match is not None:
        return match.group(1)

    match = re.search(r"[?&]id=([A-Za-z0-9_-]{10,})", view_url)
    if match is not None:
        return match.group(1)

    raise ValueError("Link Google Drive tidak valid. Pastikan formatnya seperti .../file/d/<FILE_ID>/view.")


GOOGLE_DRIVE_FILE_ID = _extract_google_drive_file_id(GOOGLE_DRIVE_VIEW_URL)


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _download_google_drive_file(file_id: str) -> bytes:
    jar = CookieJar()
    opener = build_opener(HTTPCookieProcessor(jar))

    def _fetch(url: str) -> tuple[str, bytes]:
        req = Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0",
                "Accept": "text/html,application/octet-stream,*/*",
            },
        )
        with opener.open(req) as resp:
            content_type = resp.headers.get("Content-Type", "")
            body = resp.read()
        return content_type, body

    base_url = "https://drive.google.com/uc"
    alt_url = "https://drive.usercontent.google.com/download"

    for direct_base in (alt_url, base_url):
        content_type, body = _fetch(
            f"{direct_base}?{urlencode({'export': 'download', 'confirm': 't', 'id': file_id})}"
        )
        if "text/html" not in content_type.lower():
            return body
        if body[:4] == b"PK\x03\x04":
            return body

    content_type, body = _fetch(f"{base_url}?{urlencode({'export': 'download', 'id': file_id})}")
    if "text/html" not in content_type.lower():
        return body
    if body[:4] == b"PK\x03\x04":
        return body

    confirm_token = None
    for cookie in jar:
        if cookie.name.startswith("download_warning"):
            confirm_token = cookie.value
            break

    text = body.decode("utf-8", errors="ignore")
    if confirm_token is None:
        m = re.search(r"confirm=([0-9A-Za-z_-]+)", text)
        if m is not None:
            confirm_token = m.group(1)
    if confirm_token is None:
        m = re.search(r'name="confirm"\s+value="([^"]+)"', text)
        if m is not None:
            confirm_token = m.group(1)

    if confirm_token is None:
        confirm_token = "t"

    for confirm_base in (alt_url, base_url):
        content_type2, body2 = _fetch(
            f"{confirm_base}?{urlencode({'export': 'download', 'confirm': confirm_token, 'id': file_id})}"
        )
        if "text/html" not in content_type2.lower():
            return body2
        if body2[:4] == b"PK\x03\x04":
            return body2

    raise RuntimeError(
        "Gagal mengunduh dataset dari Google Drive. Unduh manual dari tautan sumber, lalu ekstrak file CSV "
        "ke folder submission/data (mis. orders_dataset.csv dan order_items_dataset.csv)."
    )


def _extract_zip_bytes(zip_bytes: bytes, out_dir: Path) -> None:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for member in zf.namelist():
            if member.endswith("/"):
                continue
            if not member.lower().endswith(".csv"):
                continue
            target_name = Path(member).name
            out_path = out_dir / target_name
            with zf.open(member) as src, open(out_path, "wb") as dst:
                dst.write(src.read())


def _find_existing_file(data_dir: Path, candidates: list[str]) -> Path | None:
    for name in candidates:
        p = data_dir / name
        if p.exists():
            return p
    return None


@st.cache_data(show_spinner=False)
def _ensure_ecommerce_files() -> dict[str, Path]:
    data_dir = _project_root() / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    file_candidates = {
        "orders": ["orders_dataset.csv", "olist_orders_dataset.csv"],
        "order_items": ["order_items_dataset.csv", "olist_order_items_dataset.csv"],
        "products": ["products_dataset.csv", "olist_products_dataset.csv"],
        "customers": ["customers_dataset.csv", "olist_customers_dataset.csv"],
        "reviews": ["order_reviews_dataset.csv", "olist_order_reviews_dataset.csv"],
        "category_translation": ["product_category_name_translation.csv"],
    }

    existing_paths: dict[str, Path] = {}
    for key, candidates in file_candidates.items():
        found = _find_existing_file(data_dir, candidates)
        if found is not None:
            existing_paths[key] = found

    if "orders" in existing_paths and "order_items" in existing_paths:
        return existing_paths

    zip_or_csv_bytes = _download_google_drive_file(GOOGLE_DRIVE_FILE_ID)
    if zip_or_csv_bytes[:4] == b"PK\x03\x04":
        _extract_zip_bytes(zip_or_csv_bytes, data_dir)
    else:
        (data_dir / "main_data.csv").write_bytes(zip_or_csv_bytes)

    extracted_paths: dict[str, Path] = {}
    for key, candidates in file_candidates.items():
        found = _find_existing_file(data_dir, candidates)
        if found is not None:
            extracted_paths[key] = found

    if "orders" not in extracted_paths or "order_items" not in extracted_paths:
        raise FileNotFoundError(
            "Dataset e-commerce belum siap. Pastikan minimal file orders_dataset.csv dan "
            "order_items_dataset.csv ada di folder submission/data atau tautan Google Drive dapat diakses."
        )

    return extracted_paths


@st.cache_data(show_spinner=False)
def _load_order_level_data() -> pd.DataFrame:
    paths = _ensure_ecommerce_files()

    orders_df = pd.read_csv(paths["orders"])
    order_items_df = pd.read_csv(paths["order_items"])

    products_df = pd.read_csv(paths["products"]) if "products" in paths else None
    customers_df = pd.read_csv(paths["customers"]) if "customers" in paths else None
    reviews_df = pd.read_csv(paths["reviews"]) if "reviews" in paths else None
    translation_df = pd.read_csv(paths["category_translation"]) if "category_translation" in paths else None

    if "order_purchase_timestamp" in orders_df.columns:
        orders_df["order_purchase_timestamp"] = pd.to_datetime(orders_df["order_purchase_timestamp"], errors="coerce")

    for col in ("order_delivered_customer_date", "order_estimated_delivery_date"):
        if col in orders_df.columns:
            orders_df[col] = pd.to_datetime(orders_df[col], errors="coerce")

    order_items_agg = order_items_df.groupby("order_id", as_index=False).agg(
        revenue=("price", "sum"),
        freight=("freight_value", "sum") if "freight_value" in order_items_df.columns else ("price", "size"),
        items=("order_item_id", "count") if "order_item_id" in order_items_df.columns else ("price", "size"),
    )
    if "freight_value" not in order_items_df.columns:
        order_items_agg = order_items_agg.rename(columns={"freight": "items_proxy"}).drop(columns=["items_proxy"])
        order_items_agg["freight"] = 0.0

    order_df = orders_df.merge(order_items_agg, on="order_id", how="inner")
    order_df["order_total"] = order_df["revenue"].fillna(0) + order_df["freight"].fillna(0)

    category_col = None
    if products_df is not None and "product_id" in order_items_df.columns and "product_id" in products_df.columns:
        prod = products_df[["product_id"] + ([c for c in ["product_category_name"] if c in products_df.columns])]
        item_cat_df = order_items_df.merge(prod, on="product_id", how="left")
        if "product_category_name" in item_cat_df.columns:
            if translation_df is not None and "product_category_name" in translation_df.columns:
                merged = item_cat_df.merge(
                    translation_df,
                    on="product_category_name",
                    how="left",
                )
                if "product_category_name_english" in merged.columns:
                    item_cat_df["category"] = merged["product_category_name_english"].fillna(
                        merged["product_category_name"]
                    )
                else:
                    item_cat_df["category"] = item_cat_df["product_category_name"]
            else:
                item_cat_df["category"] = item_cat_df["product_category_name"]

            category_col = "category"
            category_per_order = (
                item_cat_df.groupby("order_id")[category_col]
                .agg(lambda s: s.dropna().mode().iloc[0] if not s.dropna().empty else None)
                .reset_index()
            )
            order_df = order_df.merge(category_per_order, on="order_id", how="left")

    if customers_df is not None and "customer_id" in order_df.columns and "customer_id" in customers_df.columns:
        keep_cols = [c for c in ["customer_id", "customer_state", "customer_city"] if c in customers_df.columns]
        if keep_cols:
            order_df = order_df.merge(customers_df[keep_cols].drop_duplicates("customer_id"), on="customer_id", how="left")

    if reviews_df is not None and "order_id" in reviews_df.columns and "review_score" in reviews_df.columns:
        review_agg = reviews_df.groupby("order_id", as_index=False).agg(review_score=("review_score", "mean"))
        order_df = order_df.merge(review_agg, on="order_id", how="left")

    if "order_delivered_customer_date" in order_df.columns and "order_purchase_timestamp" in order_df.columns:
        order_df["delivery_days"] = (
            order_df["order_delivered_customer_date"] - order_df["order_purchase_timestamp"]
        ).dt.total_seconds() / 86400

    if "order_purchase_timestamp" in order_df.columns:
        order_df["purchase_date"] = order_df["order_purchase_timestamp"].dt.date
        order_df["year_month"] = order_df["order_purchase_timestamp"].dt.to_period("M").astype(str)
        order_df["purchase_hour"] = order_df["order_purchase_timestamp"].dt.hour

    main_csv_path = _project_root() / "data" / "main_data.csv"
    try:
        order_df.to_csv(main_csv_path, index=False)
    except Exception:
        pass

    return order_df


def main() -> None:
    st.set_page_config(page_title=f"{DATASET_NAME} Dashboard", layout="wide")
    st.title(f"{DATASET_NAME} Dashboard")

    with st.expander("Sumber Dataset", expanded=False):
        st.write(GOOGLE_DRIVE_VIEW_URL)

    try:
        order_df = _load_order_level_data()
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    with st.sidebar:
        st.header("Filter")

        enable_date_filter = st.checkbox("Filter tanggal", value=False)

        min_date = (
            pd.to_datetime(order_df["purchase_date"]).min().date()
            if "purchase_date" in order_df.columns and not order_df["purchase_date"].isna().all()
            else None
        )
        max_date = (
            pd.to_datetime(order_df["purchase_date"]).max().date()
            if "purchase_date" in order_df.columns and not order_df["purchase_date"].isna().all()
            else None
        )
        start_date = min_date
        end_date = max_date
        if enable_date_filter:
            try:
                if min_date is None or max_date is None:
                    raise ValueError("Kolom tanggal pembelian tidak tersedia.")

                picked = st.date_input(
                    "Rentang tanggal",
                    value=(min_date, max_date),
                    min_value=min_date,
                    max_value=max_date,
                )
                if isinstance(picked, tuple) and len(picked) == 2:
                    start_date, end_date = picked
                else:
                    start_date = picked
                    end_date = picked
            except Exception:
                st.warning("Rentang tanggal tidak valid. Menampilkan semua tanggal.")
                start_date = min_date
                end_date = max_date

        selected_statuses: list[str] | None = None
        if "order_status" in order_df.columns:
            statuses = sorted(order_df["order_status"].dropna().astype(str).unique().tolist())
            selected_statuses = st.multiselect("Order status", options=statuses, default=statuses)

        selected_categories: list[str] | None = None
        if "category" in order_df.columns:
            categories = sorted(order_df["category"].dropna().astype(str).unique().tolist())
            default_categories = categories if len(categories) <= 20 else categories[:20]
            selected_categories = st.multiselect("Kategori produk", options=categories, default=default_categories)

        selected_states: list[str] | None = None
        if "customer_state" in order_df.columns:
            states = sorted(order_df["customer_state"].dropna().astype(str).unique().tolist())
            selected_states = st.multiselect("Customer state", options=states, default=states)

    filtered_df = order_df.copy()

    if enable_date_filter and start_date is not None and end_date is not None and "purchase_date" in filtered_df.columns:
        start_d = pd.to_datetime(start_date).date()
        end_d = pd.to_datetime(end_date).date()
        purchase_dates = pd.to_datetime(filtered_df["purchase_date"], errors="coerce").dt.date
        filtered_df = filtered_df[(purchase_dates >= start_d) & (purchase_dates <= end_d)].copy()

    if selected_statuses is not None and "order_status" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["order_status"].astype(str).isin(selected_statuses)].copy()

    if selected_categories is not None and "category" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["category"].astype(str).isin(selected_categories)].copy()

    if selected_states is not None and "customer_state" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["customer_state"].astype(str).isin(selected_states)].copy()

    if filtered_df.empty:
        st.warning("Data kosong untuk filter yang dipilih. Ubah filter di sidebar.")
        return

    total_orders = (
        int(filtered_df["order_id"].nunique())
        if "order_id" in filtered_df.columns
        else int(filtered_df.shape[0])
    )
    total_revenue = float(filtered_df["order_total"].sum()) if "order_total" in filtered_df.columns else 0.0
    avg_order_value = float(filtered_df["order_total"].mean()) if "order_total" in filtered_df.columns else 0.0

    delivery_avg = (
        float(filtered_df["delivery_days"].dropna().mean())
        if "delivery_days" in filtered_df.columns and not filtered_df["delivery_days"].dropna().empty
        else None
    )
    review_avg = (
        float(filtered_df["review_score"].dropna().mean())
        if "review_score" in filtered_df.columns and not filtered_df["review_score"].dropna().empty
        else None
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total orders", f"{total_orders:,}")
    m2.metric("Total revenue", f"{total_revenue:,.2f}")
    m3.metric("Avg order value", f"{avg_order_value:,.2f}")
    m4.metric("Avg delivery (days)", "-" if delivery_avg is None else f"{delivery_avg:.1f}")
    m5.metric("Avg review score", "-" if review_avg is None else f"{review_avg:.2f}")

    st.subheader("Pertanyaan 1: Tren Order dan Revenue per Bulan")
    if "year_month" in filtered_df.columns:
        monthly_df = (
            filtered_df.groupby("year_month", as_index=False)
            .agg(orders=("order_id", "nunique"), revenue=("order_total", "sum"))
            .sort_values("year_month")
        )
        c1, c2 = st.columns(2)
        with c1:
            st.line_chart(monthly_df.set_index("year_month")[["orders"]])
        with c2:
            st.line_chart(monthly_df.set_index("year_month")[["revenue"]])
    else:
        st.info("Kolom waktu pembelian tidak tersedia untuk membuat tren bulanan.")

    st.subheader("Pertanyaan 2: Kategori Produk Teratas berdasarkan Revenue")
    if "category" in filtered_df.columns:
        top_cat_df = (
            filtered_df.groupby("category", as_index=False)
            .agg(revenue=("order_total", "sum"), orders=("order_id", "nunique"))
            .sort_values("revenue", ascending=False)
            .head(15)
        )
        st.bar_chart(top_cat_df.set_index("category")[["revenue"]])
        st.dataframe(top_cat_df, use_container_width=True)
    else:
        st.info("Kolom kategori produk tidak tersedia. Pastikan file products_dataset.csv ada di folder data.")

    st.subheader("Analisis Tambahan: Distribusi Waktu Pengiriman")
    if "delivery_days" in filtered_df.columns:
        delivered = filtered_df["delivery_days"].dropna()
        if delivered.empty:
            st.info("Tidak ada data delivery yang valid pada filter saat ini.")
        else:
            bins = [-0.01, 1, 3, 7, 14, 30, 3650]
            labels = ["<=1", "2-3", "4-7", "8-14", "15-30", ">30"]
            tmp = filtered_df.dropna(subset=["delivery_days"]).copy()
            tmp["delivery_bucket"] = pd.cut(tmp["delivery_days"], bins=bins, labels=labels)
            bucket_df = tmp.groupby("delivery_bucket", as_index=False).agg(orders=("order_id", "nunique"))
            bucket_df["delivery_bucket"] = bucket_df["delivery_bucket"].astype(str)
            st.bar_chart(bucket_df.set_index("delivery_bucket")[["orders"]])
            st.dataframe(bucket_df, use_container_width=True)
    else:
        st.info("Kolom tanggal pengiriman tidak tersedia di dataset.")

    st.subheader("Analisis Lanjutan: Manual Grouping Jam Pembelian")
    if "purchase_hour" in filtered_df.columns:
        time_bins = [-0.1, 5, 10, 14, 18, 23]
        time_labels = ["Dini Hari (0-5)", "Pagi (6-10)", "Siang (11-14)", "Sore (15-18)", "Malam (19-23)"]
        tg = filtered_df.copy()
        tg["time_group"] = pd.cut(tg["purchase_hour"], bins=time_bins, labels=time_labels, include_lowest=True)
        time_group_df = (
            tg.groupby("time_group", as_index=False)
            .agg(orders=("order_id", "nunique"), revenue=("order_total", "sum"))
        )
        time_group_df["time_group"] = time_group_df["time_group"].astype(str)
        st.bar_chart(time_group_df.set_index("time_group")[["orders"]])
        st.dataframe(time_group_df, use_container_width=True)
    else:
        st.info("Kolom jam pembelian tidak tersedia.")

    st.subheader("Data (Preview)")
    st.dataframe(filtered_df.tail(50), use_container_width=True)


if __name__ == "__main__":
    main()
