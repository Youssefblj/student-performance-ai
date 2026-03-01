from pycaret.classification import *
import pandas as pd

# تحميل البيانات
data = pd.read_csv('Student_performance_data.csv')

# إعداد بيئة التصنيف
clf = setup(
    data,
    target='GradeClass',
    session_id=123,
    numeric_features=['Age', 'StudyTimeWeekly', 'Absences'],
    categorical_features=[
        'Gender',
        'Ethnicity',
        'ParentalEducation',
        'ParentalSupport',
        'Extracurricular',
        'Sports',
        'Music',
        'Volunteering'
    ],
    ignore_features=['StudentID','GPA']
)

# مقارنة جميع النماذج
best_model = compare_models()

# حفظ أفضل نموذج
save_model(best_model, 'student_performance_model')

print("تم حفظ النموذج بنجاح")

#API
create_api(best_model, "BestModelApi")