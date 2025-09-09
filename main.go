package main

import (
	"fmt"
	"log"
	"math"
)

// stat holds the mean and standard deviation for a feature.
type stat struct {
	mean float64
	std  float64 // Standard Deviation
}

// NaiveBayesClassifier holds the summary data for the model.
type NaiveBayesClassifier struct {
	summaries map[string][]stat // map[class_label][]stats_per_feature
	priors    map[string]float64 // map[class_label]prior_probability
}

// New creates and returns a new NaiveBayesClassifier.
func New() *NaiveBayesClassifier {
	return &NaiveBayesClassifier{
		summaries: make(map[string][]stat),
		priors:    make(map[string]float64),
	}
}

// Fit trains the Naive Bayes model.
// It calculates the mean, standard deviation, and prior probability for each class.
func (nbc *NaiveBayesClassifier) Fit(X [][]float64, y []string) {
	if len(X) != len(y) {
		log.Fatal("Mismatched lengths for features (X) and labels (y)")
	}
	if len(X) == 0 {
		log.Fatal("Cannot train on empty dataset")
	}

	// Separate training data by class
	datasetByClass := make(map[string][][]float64)
	for i, classLabel := range y {
		datasetByClass[classLabel] = append(datasetByClass[classLabel], X[i])
	}

	// Calculate summaries (mean, std dev) and priors for each class
	for classLabel, instances := range datasetByClass {
		// Calculate prior probability for the class
		nbc.priors[classLabel] = float64(len(instances)) / float64(len(y))

		// Calculate mean and std dev for each feature in the class
		nbc.summaries[classLabel] = summariseFeatures(instances)
	}
}

// Predict makes a prediction for a single new data point.
func (nbc *NaiveBayesClassifier) Predict(x []float64) (string, error) {
	if len(nbc.priors) == 0 {
		return "", fmt.Errorf("classifier has not been trained yet; call Fit() first")
	}

	bestLabel := ""
	maxProbability := -1.0

	// Calculate the posterior probability for each class
	for classLabel, classSummaries := range nbc.summaries {
		// Start with the log of the prior probability for the class
		posterior := math.Log(nbc.priors[classLabel])

		// Add the log of the likelihood for each feature
		for i, featureStat := range classSummaries {
			likelihood := calculateProbability(x[i], featureStat.mean, featureStat.std)
			if likelihood > 0 { // Avoid taking log of zero
				posterior += math.Log(likelihood)
			}
		}

		// Choose the class with the highest posterior probability
		if maxProbability == -1.0 || posterior > maxProbability {
			maxProbability = posterior
			bestLabel = classLabel
		}
	}

	return bestLabel, nil
}

// summariseFeatures calculates the mean and standard deviation for each feature column.
func summariseFeatures(instances [][]float64) []stat {
	numFeatures := len(instances[0])
	summaries := make([]stat, numFeatures)

	for i := 0; i < numFeatures; i++ {
		// Extract the column for the current feature
		var featureColumn []float64
		for _, instance := range instances {
			featureColumn = append(featureColumn, instance[i])
		}

		// Calculate mean
		sum := 0.0
		for _, val := range featureColumn {
			sum += val
		}
		mean := sum / float64(len(featureColumn))

		// Calculate standard deviation
		variance := 0.0
		for _, val := range featureColumn {
			variance += math.Pow(val-mean, 2)
		}
		std := math.Sqrt(variance / float64(len(featureColumn)-1)) // Using n-1 for sample std dev

		// To avoid division by zero if a feature has no variance
		if std == 0 {
			std = 1e-4
		}

		summaries[i] = stat{mean: mean, std: std}
	}
	return summaries
}

// calculateProbability calculates the Gaussian probability density function for a value x.
// This gives us the likelihood P(x | C).
func calculateProbability(x, mean, std float64) float64 {
	exponent := math.Exp(-math.Pow(x-mean, 2) / (2 * math.Pow(std, 2)))
	return (1 / (math.Sqrt(2*math.Pi) * std)) * exponent
}

func main() {
	// --- 1. Training Data ---
	// A dataset to classify fruits based on weight (grams) and color (scored 1-10).
	// Features: [weight, color_score]
	X_train := [][]float64{
		{300, 8}, {320, 9}, {290, 7}, // Apples (heavy, red-ish)
		{100, 4}, {110, 3}, {120, 5}, // Lemons (light, yellow-ish)
		{330, 8}, {130, 4},           // More apples and lemons
	}
	// Labels
	y_train := []string{
		"apple", "apple", "apple",
		"lemon", "lemon", "lemon",
		"apple", "lemon",
	}

	// --- 2. Create and Train the Classifier ---
	classifier := New()
	classifier.Fit(X_train, y_train)
	fmt.Println("Classifier trained successfully! 🚀")
	fmt.Printf("Class Priors: %v\n", classifier.priors)
	fmt.Printf("Summaries: %v\n\n", classifier.summaries)

	// --- 3. Make a Prediction ---
	// Let's predict a new fruit: weight=310g, color_score=7
	newFruit := []float64{310, 7}
	prediction, err := classifier.Predict(newFruit)
	if err != nil {
		log.Fatalf("Prediction failed: %v", err)
	}

	fmt.Printf("Predicting for features [weight=%.0f, color_score=%.0f]...\n", newFruit[0], newFruit[1])
	fmt.Printf("✨ The predicted class is: %s\n", prediction)

	// Another prediction: weight=115g, color_score=4
	anotherFruit := []float64{115, 4}
	prediction, err = classifier.Predict(anotherFruit)
	if err != nil {
		log.Fatalf("Prediction failed: %v", err)
	}
	fmt.Printf("\nPredicting for features [weight=%.0f, color_score=%.0f]...\n", anotherFruit[0], anotherFruit[1])
	fmt.Printf("✨ The predicted class is: %s\n", prediction)
}