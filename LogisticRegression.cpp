#include <iostream>
#include <string>
#include <fstream>
#include <sstream>
#include <vector>
#include <math.h>
#include <algorithm>
#include <cfloat>

using namespace std;

double alpha = 0.01;
double e = 2.71828;
double exponent;
double correct;
int incorrect;
double accuracy;
double truePositives;  // if the algorithm predicts a student to graduate and they graduate
double falsePositives; // if the algorithm predicts a student to graduate but instead they dropout
double falseNegatives; // if the algorithm predicts a student to dropbut instead they graduate
double trueNegatives;  // if the algorithm predicts a student to dropout and they dropout

vector<vector<double>> InputMatrix;
vector<vector<double>> InputMatrix2;

vector<double> inputs;
vector<double> inputs2;

vector<double> ExpectedOutput;
vector<double> ExpectedOutput2;

vector<double> PredictedOutput;
vector<double> PredictedOutput2;

vector<double> weight(36, 0.2);

void minMaxNormalize(vector<vector<double>> &matrix)
{
	for (int col = 0; col < matrix[0].size(); col++) // goes through each column of matrix
	{
		double min_val = DBL_MAX; // initialize min and max to largest and smallest num possible
		double max_val = -DBL_MAX;

		for (int row = 0; row < matrix.size(); row++) // goes through each row of matrix
		{
			if (matrix[row][col] < min_val) // if the value at [row][col] is less then min val, then set min val to [row][col]
			{
				min_val = matrix[row][col];
			}
			if (matrix[row][col] > max_val) // if the value at [row][col] is more then max val, then set max val to [row][col]
			{
				max_val = matrix[row][col];
			}
		}
		for (int row = 0; row < matrix.size(); row++)
		{
			matrix[row][col] = (matrix[row][col] - min_val) / (max_val - min_val);
		}
	}
}

double HypothesisFunction(double e, double exponent)
{
	double PredVal = 1.0 / (1.0 + pow(e, -exponent));
	return PredVal;
}

void Update(vector<vector<double>> &InputMatrix, vector<double> &ExpectedOutput, vector<double> &PredictedOutput, vector<double> &weight, double alpha, int i)
{
	for (int j = 0; j < InputMatrix[i].size(); j++) // traverses through each value in the row.
	{
		weight[j] = weight[j] + (alpha * (ExpectedOutput[i] - PredictedOutput[i]) * InputMatrix[i][j]);
	}
}

void GradientAscent(vector<vector<double>> &InputMatrix, vector<double> &ExpectedOutput, vector<double> &PredictedOutput, vector<double> &weight, double alpha)
{
	double e = 2.71828;
	for (int i = 0; i < InputMatrix.size(); i++) // traverses through all the rows i = Row #
	{
		double exponent = 0.0;
		for (int j = 0; j < InputMatrix[i].size(); j++) // for the current row, calculate the exponent. j = value in current row
		{
			exponent += (weight[j] * InputMatrix[i][j]);
		}

		double PredVal = HypothesisFunction(e, exponent); // For current row, calculate the predicted target value given the inputs and input to the vector of predicted values.
		PredictedOutput.push_back(PredVal);

		Update(InputMatrix, ExpectedOutput, PredictedOutput, weight, alpha, i); // Updates the weights
	}
}

int main()
{
	ifstream inputFile("dataset/training-data.csv");

	if (!inputFile.is_open())
	{
		cout << "Error opening training-data.csv." << endl;
		return 1;
	}

	string line;
	if (getline(inputFile, line)) // skip the header
	{
	}

	while (getline(inputFile, line))
	{
		stringstream ss(line);
		string field;
		vector<double> currentRow;

		while (getline(ss, field, ';')) // Parse each line until delimiter ';' is reached
		{
			try
			{
				if (!field.empty())
				{
					currentRow.push_back(stod(field));
				}
			}
			catch (const std::invalid_argument &e)
			{
				cerr << "Warning: Could not convert '" << field << "'. Using 0.0" << endl;
				currentRow.push_back(0.0);
			}
		}

		if (!currentRow.empty()) // separate the target row
		{
			ExpectedOutput.push_back(currentRow.back()); // get the last element
			currentRow.pop_back();						 // Remove from row
			InputMatrix.push_back(currentRow);
		}
	}
	inputFile.close();

	minMaxNormalize(InputMatrix); // normalize the data values

	// Stochastic Gradient Ascent
	for (int iter = 0; iter < 1000; iter++)
	{
		PredictedOutput.clear();

		GradientAscent(InputMatrix, ExpectedOutput, PredictedOutput, weight, alpha);

		cout << "#" << iter << " " << weight[0] << " | " << weight[1] << " | " << weight[2] << endl;
	}

	ifstream inputFile2("dataset/testing-data.csv");
	if (!inputFile2.is_open())
	{
		cout << "Error opening testing-data.csv." << endl;
		return 1;
	}

	string line2;
	if (getline(inputFile2, line2))
	{
	}

	while (getline(inputFile2, line2))
	{
		stringstream ss(line2);
		string field;
		vector<double> currentRow;

		while (getline(ss, field, ';'))
		{
			try
			{
				if (!field.empty())
				{
					currentRow.push_back(stod(field));
				}
			}
			catch (const std::invalid_argument &e)
			{
				cerr << "Warning: Could not convert '" << field << "'. Using 0.0" << endl;
				currentRow.push_back(0.0);
			}
		}

		if (!currentRow.empty())
		{
			ExpectedOutput2.push_back(currentRow.back());
			currentRow.pop_back();
			InputMatrix2.push_back(currentRow);
		}
	}
	inputFile2.close();

	minMaxNormalize(InputMatrix2);

	for (int i = 0; i < InputMatrix2.size(); i++) // traverses through all the rows
	{
		double exponent = 0.0;
		for (int j = 0; j < InputMatrix2[i].size(); j++) // for the current row, calculate the exponent using the updated weights created from the previous gradient descent.
		{
			exponent += (weight[j] * InputMatrix2[i][j]);
		}

		double PredVal = HypothesisFunction(e, exponent); // predict the output given our updated weight

		if (PredVal >= 0.5) // converts the output to simple 1 or 0 binary output.
		{
			PredVal = 1;
		}
		else
		{
			PredVal = 0.0;
		}

		PredictedOutput2.push_back(PredVal); // add the values into a respective vector.
	}

	for (int i = 0; i < PredictedOutput2.size(); i++) // compare the predicted output from the hypothesis function to actual output
	{

		if (PredictedOutput2[i] == ExpectedOutput2[i])
		{
			correct += 1;
			if (i > 1069)
			{
				cout << PredictedOutput2[i] << " | " << ExpectedOutput2[i] << "     " << " CORRECT " << endl;
			}
		}
		else
		{
			incorrect += 1;
			if (i > 1069)
			{
				cout << PredictedOutput2[i] << " | " << ExpectedOutput2[i] << "     " << " INCORRECT " << endl;
			}
		}
	}

	cout << "NUMBER CORRECT: " << correct << endl;

	cout << "NUMBER INCORRECT: " << incorrect << endl;

	for (int i = 0; i < ExpectedOutput2.size(); i++)
	{
		if (PredictedOutput2[i] == 1 && ExpectedOutput2[i] == 1)
		{
			truePositives++;
		}
		else if (PredictedOutput2[i] == 1 && ExpectedOutput2[i] == 0)
		{
			falsePositives++;
		}
		else if (PredictedOutput2[i] == 0 && ExpectedOutput2[i] == 1)
		{
			falseNegatives++;
		}
		else
		{
			trueNegatives++;
		}
	}
	double accuracy = (truePositives + trueNegatives) / (truePositives + falsePositives + falseNegatives + trueNegatives);
	cout << "Accuracy " << accuracy * 100 << "%" << endl;

	double precision = truePositives / (truePositives + falsePositives); // Precision indicates out of all positive predictions, how many are actually positive.
	cout << "Precision: " << precision * 100 << "%" << endl;

	double recall = truePositives / (truePositives + falseNegatives); // Recall indicates out of all actually positive values, how many are predicted positive.
	cout << "Recall: " << recall * 100 << "%" << endl;
}