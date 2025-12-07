package com.mnist.evaluation;

public class ConfusionMatrix {
    private final int[][] matrix;
    private final int numClasses;

    public ConfusionMatrix(int numClasses) {
        this.numClasses = numClasses;
        this.matrix = new int[numClasses][numClasses];
    }

    public void add(int actual, int predicted) {
        matrix[actual][predicted]++;
    }

    public void print() {
        System.out.println("\n=== Matrice de Confusion ===");
        System.out.print("    ");
        for (int i = 0; i < numClasses; i++) {
            System.out.printf("%4d", i);
        }
        System.out.println();

        for (int i = 0; i < numClasses; i++) {
            System.out.printf("%2d: ", i);
            for (int j = 0; j < numClasses; j++) {
                System.out.printf("%4d", matrix[i][j]);
            }
            System.out.println();
        }
    }

    public double getAccuracy() {
        int correct = 0, total = 0;
        for (int i = 0; i < numClasses; i++) {
            for (int j = 0; j < numClasses; j++) {
                if (i == j) correct += matrix[i][j];
                total += matrix[i][j];
            }
        }
        return total > 0 ? (double) correct / total : 0.0;
    }
}