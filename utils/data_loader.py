import pandas as pd

def load_data(path="../data/raw/"):
    customers = pd.read_csv(path + "olist_customers_dataset.csv")
    geolocation = pd.read_csv(path + "olist_geolocation_dataset.csv")
    order_items = pd.read_csv(path + "olist_order_items_dataset.csv")
    order_payments = pd.read_csv(path + "olist_order_payments_dataset.csv")
    order_reviews = pd.read_csv(path + "olist_order_reviews_dataset.csv")
    orders = pd.read_csv(path + "olist_orders_dataset.csv")
    products = pd.read_csv(path + "olist_products_dataset.csv")
    sellers = pd.read_csv(path + "olist_sellers_dataset.csv")
    category_translation = pd.read_csv(path + "product_category_name_translation.csv")

    return {
        "customers": customers,
        "geolocation": geolocation,
        "order_items": order_items,
        "order_payments": order_payments,
        "order_reviews": order_reviews,
        "orders": orders,
        "products": products,
        "sellers": sellers,
        "category_translation": category_translation
    }