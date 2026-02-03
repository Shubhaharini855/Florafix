from disease_knowledge import DISEASE_INFO

def get_farming_advice(disease_name):
    info = DISEASE_INFO.get(disease_name)

    if info is None:
        return (
            f"Disease detected: {disease_name}\n\n"
            "General Advice:\n"
            "- Regularly monitor crops\n"
            "- Maintain field hygiene\n"
            "- Consult local agriculture officer if symptoms increase"
        )

    advice = f"""
Disease Name: {disease_name}

Symptoms:
{info['symptoms']}

Treatment:
{info['treatment']}

Prevention:
{info['prevention']}

To add additionally:
- Monitor plants weekly
- Avoid excess irrigation
- Follow recommended fertilizer schedule
"""

    return advice.strip()
