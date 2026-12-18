import mlflow
import dagshub  

dagshub.init(repo_owner='ahmadmuazasad2018', repo_name='mlops-project', mlflow=True)
mlflow.set_tracking_uri('https://dagshub.com/ahmadmuazasad2018/mlops-project.mlflow')  # Replace with your URI