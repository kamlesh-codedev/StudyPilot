from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def build_sample_pdf(output_path: str = "sample.pdf") -> None:
    doc = SimpleDocTemplate(output_path, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("DBMS Lecture Notes - Page 1", styles["Normal"]))
    story.append(Spacer(1, 8))
    story.append(Paragraph("Normalization", styles["Heading1"]))
    story.append(
        Paragraph(
            "Database normali-<br/>zation is a technique to reduce redundancy and improve data integrity across relational tables.",
            styles["Normal"],
        )
    )
    story.append(Spacer(1, 10))
    story.append(Paragraph("SQL Query Example", styles["Heading2"]))
    story.append(
        Paragraph(
            "SELECT student_id, course_code<br/>FROM enrollments<br/>WHERE grade != 'F';",
            styles["Code"],
        )
    )
    story.append(Spacer(1, 12))

    table_data = [
        ["ID", "Name", "Department"],
        ["1", "Arun", "CSE"],
        ["2", "Bala", "ECE"],
        ["3", "Divya", "IT"],
    ]
    tbl = Table(table_data)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
            ]
        )
    )
    story.append(tbl)
    story.append(Spacer(1, 12))
    story.append(Paragraph("1", styles["Normal"]))

    doc.build(story)


if __name__ == "__main__":
    build_sample_pdf()
    print("Created sample.pdf")
