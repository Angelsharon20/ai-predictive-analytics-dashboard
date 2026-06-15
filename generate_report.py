from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
import pandas as pd

def create_report():
    df = pd.read_csv("data/sales.csv")

    c = canvas.Canvas("reports/sales_report.pdf", pagesize=letter)
    c.drawString(100, 750, "Predictive Analytics Report")
    c.drawString(100, 730, "--------------------------------")

    c.drawString(100, 700, f"Total Records: {len(df)}")
    c.drawString(100, 680, f"Average Sales: {df['Sales'].mean():.2f}")
    c.drawString(100, 660, f"Max Sales: {df['Sales'].max()}")
    c.drawString(100, 640, f"Min Sales: {df['Sales'].min()}")

    c.save()

    print("PDF Report Created")