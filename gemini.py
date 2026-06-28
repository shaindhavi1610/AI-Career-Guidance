from flask import Flask, request, jsonify
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# --------------------------
# Courses Recommendation API
# --------------------------
try:
    courses_df = pd.read_csv('courses.csv')
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(courses_df['Skills'])
    print("Successfully loaded 'courses.csv'.")
except Exception as e:
    print("Error loading courses:", e)
    courses_df = pd.DataFrame()
    tfidf_matrix = None

@app.route('/recommend', methods=['GET'])
def recommend_courses():
    if courses_df.empty:
        return jsonify({'recommendations': []})

    query = request.args.get('query', '')
    if not query:
        return jsonify({'recommendations': []})

    query_vec = vectorizer.transform([query])
    similarity = cosine_similarity(query_vec, tfidf_matrix)
    top_idx = similarity[0].argsort()[-5:][::-1]

    recommendations = []
    for idx in top_idx:
     recommendations.append({
    "Title of Course": courses_df.iloc[idx]['Title of Course'],
    "Platform": courses_df.iloc[idx]['Platform'],
    "URL": courses_df.iloc[idx]['URL'],
    "Skills": courses_df.iloc[idx]['Skills'],
    "Roles": courses_df.iloc[idx]['Roles']
    })

    return jsonify({'recommendations': recommendations})

# --------------------------
# Career Prediction API
# --------------------------
@app.route('/career-predict', methods=['POST'])
def career_predict():
    data = request.get_json()
    user_input = data.get('user_input', '').lower().strip()

    if not user_input:
        return jsonify({"prediction": "Please provide your skills."})

    if user_input in ["hi", "hello"]:
        return jsonify({"prediction": "Hello! 😊 Tell me your skills."})

    if user_input in ["ok", "next"]:
        return jsonify({"prediction": "Tell me your skills like Python, AI, Design..."})

    keyword_roles = {

    # 💻 Programming & Development
    'python': ["Python Developer", "Data Scientist", "Machine Learning Engineer", "Backend Developer"],
    'java': ["Java Developer", "Software Engineer", "Android Developer"],
    'c++': ["C++ Developer", "Game Developer", "Embedded Systems Engineer"],
    'javascript': ["Frontend Developer", "Full Stack Developer", "Web Developer"],
    'html': ["Frontend Developer", "Web Designer"],
    'css': ["UI Developer", "Web Designer"],
    'react': ["Frontend Developer", "React Developer"],
    'node': ["Backend Developer", "Full Stack Developer"],

    # 🤖 AI / Data
    'ai': ["AI Engineer", "Machine Learning Engineer", "Deep Learning Engineer"],
    'ml': ["Machine Learning Engineer", "Data Scientist"],
    'data': ["Data Analyst", "Data Scientist", "Data Engineer"],
    'analytics': ["Data Analyst", "Business Analyst"],
    'nlp': ["NLP Engineer", "AI Researcher"],
    'deep learning': ["Deep Learning Engineer", "AI Engineer"],

    # ☁️ Cloud / DevOps
    'cloud': ["Cloud Engineer", "AWS Engineer", "Azure Engineer"],
    'aws': ["AWS Developer", "Cloud Engineer"],
    'devops': ["DevOps Engineer", "Site Reliability Engineer"],
    'docker': ["DevOps Engineer", "Cloud Engineer"],
    'kubernetes': ["DevOps Engineer", "Cloud Architect"],

    # 🎨 Design
    'design': ["UI/UX Designer", "Product Designer"],
    'ui': ["UI Designer", "Frontend Developer"],
    'ux': ["UX Designer", "Product Designer"],
    'graphic': ["Graphic Designer", "Visual Designer"],
    'figma': ["UI/UX Designer"],
    'photoshop': ["Graphic Designer"],

    # 📈 Business / Marketing
    'marketing': ["Digital Marketer", "SEO Specialist", "Content Strategist"],
    'seo': ["SEO Specialist", "Digital Marketer"],
    'sales': ["Sales Executive", "Business Development Executive"],
    'business': ["Business Analyst", "Product Manager"],

    # 💰 Finance
    'finance': ["Financial Analyst", "Accountant", "Investment Banker"],
    'accounting': ["Accountant", "Auditor"],
    'banking': ["Banking Officer", "Financial Consultant"],

    # 🛠️ Engineering
    'mechanical': ["Mechanical Engineer", "Design Engineer"],
    'civil': ["Civil Engineer", "Site Engineer"],
    'electrical': ["Electrical Engineer", "Power Systems Engineer"],
    'electronics': ["Electronics Engineer", "Embedded Engineer"],

    # 🧪 Science / Medical
    'biology': ["Biologist", "Research Scientist"],
    'chemistry': ["Chemist", "Lab Technician"],
    'medical': ["Doctor", "Healthcare Specialist"],
    'nursing': ["Nurse", "Healthcare Assistant"],

    # 🎮 Other Tech Fields
    'game': ["Game Developer", "Game Designer"],
    'blockchain': ["Blockchain Developer", "Smart Contract Developer"],
    'iot': ["IoT Engineer", "Embedded Engineer"],
    'cybersecurity': ["Cybersecurity Analyst", "Ethical Hacker"],
    'testing': ["QA Engineer", "Software Tester"],

    # 🧑‍💼 Management
    'management': ["Project Manager", "Operations Manager"],
    'leadership': ["Team Lead", "Project Manager"],
    'hr': ["HR Manager", "Recruiter"],

    # 🎓 General fallback
    'student': ["Software Developer", "Engineer", "Analyst"]
}
    

    predicted_roles = []

    for keyword in keyword_roles:
        if keyword in user_input:
            predicted_roles.extend(keyword_roles[keyword])

    if not predicted_roles:
        return jsonify({
            "prediction": "Please mention skills like Python, AI, Web, Design..."
        })

    predicted_roles = list(set(predicted_roles))

    return jsonify({"prediction": ", ".join(predicted_roles)})

# --------------------------
# Run App
# --------------------------
if __name__ == "__main__":
    app.run(debug=True)
