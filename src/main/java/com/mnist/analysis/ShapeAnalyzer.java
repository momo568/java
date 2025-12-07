package com.mnist.analysis;

import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.HashMap;
import java.util.Map;

/**
 * Analyse les caractéristiques de forme des chiffres MNIST
 */
public class ShapeAnalyzer {

    /**
     * Caractéristiques de forme d'un chiffre
     */
    public static class ShapeFeatures {
        public final int digit;                    // Chiffre identifié (0-9)
        public final double confidence;             // Confiance (0-1)
        public final int holesCount;                // Nombre de trous
        public final int horizontalLines;           // Lignes horizontales
        public final int verticalLines;             // Lignes verticales
        public final int curves;                    // Courbes détectées
        public final boolean hasTopLoop;            // Boucle en haut
        public final boolean hasBottomLoop;         // Boucle en bas
        public final double symmetryScore;          // Score de symétrie
        public final Map<String, String> features;  // Descriptions textuelles

        public ShapeFeatures(int digit, double confidence, int holes, int hLines,
                             int vLines, int curves, boolean topLoop, boolean bottomLoop,
                             double symmetry) {
            this.digit = digit;
            this.confidence = confidence;
            this.holesCount = holes;
            this.horizontalLines = hLines;
            this.verticalLines = vLines;
            this.curves = curves;
            this.hasTopLoop = topLoop;
            this.hasBottomLoop = bottomLoop;
            this.symmetryScore = symmetry;
            this.features = new HashMap<>();
            buildDescription();
        }

        private void buildDescription() {
            switch (digit) {
                case 0 -> {
                    features.put("forme", "Ovale fermé");
                    features.put("caractéristique", "Boucle complète, symétrique");
                    features.put("trous", "1 grand trou central");
                }
                case 1 -> {
                    features.put("forme", "Ligne verticale");
                    features.put("caractéristique", "Simple trait vertical");
                    features.put("trous", "Aucun trou");
                }
                case 2 -> {
                    features.put("forme", "Courbe + base horizontale");
                    features.put("caractéristique", "Courbe en haut, ligne diagonale, base plate");
                    features.put("trous", "Aucun trou");
                }
                case 3 -> {
                    features.put("forme", "Deux courbes empilées");
                    features.put("caractéristique", "Deux demi-cercles à droite");
                    features.put("trous", "Aucun trou");
                }
                case 4 -> {
                    features.put("forme", "Ligne verticale + barre horizontale");
                    features.put("caractéristique", "Forme de '4' avec barre au milieu");
                    features.put("trous", "1 trou triangulaire");
                }
                case 5 -> {
                    features.put("forme", "Ligne horizontale + courbe");
                    features.put("caractéristique", "Barre en haut, courbe en bas");
                    features.put("trous", "Aucun trou");
                }
                case 6 -> {
                    features.put("forme", "Courbe avec boucle inférieure");
                    features.put("caractéristique", "Spirale avec boucle en bas");
                    features.put("trous", "1 trou en bas");
                }
                case 7 -> {
                    features.put("forme", "Ligne horizontale + diagonale");
                    features.put("caractéristique", "Barre en haut, descente en diagonale");
                    features.put("trous", "Aucun trou");
                }
                case 8 -> {
                    features.put("forme", "Deux boucles superposées");
                    features.put("caractéristique", "Forme de sablier ou '8'");
                    features.put("trous", "2 trous (haut et bas)");
                }
                case 9 -> {
                    features.put("forme", "Boucle supérieure + ligne");
                    features.put("caractéristique", "Boucle en haut, descente verticale");
                    features.put("trous", "1 trou en haut");
                }
            }
        }

        public String getDescription() {
            return String.format(
                    "Chiffre %d (confiance: %.1f%%):\n" +
                            "  • Forme: %s\n" +
                            "  • Caractéristique: %s\n" +
                            "  • Trous: %s\n" +
                            "  • Symétrie: %.1f%%",
                    digit, confidence * 100,
                    features.get("forme"),
                    features.get("caractéristique"),
                    features.get("trous"),
                    symmetryScore * 100
            );
        }
    }

    /**
     * Analyse la forme d'une image MNIST et extrait les caractéristiques
     */
    public static ShapeFeatures analyzeShape(INDArray image, int predictedDigit, double confidence) {
        // Reshape en 28x28
        INDArray img2D = image.reshape(28, 28);

        // Analyser les caractéristiques géométriques
        int holes = countHoles(img2D);
        int hLines = countHorizontalLines(img2D);
        int vLines = countVerticalLines(img2D);
        int curves = countCurves(img2D);
        boolean topLoop = hasTopLoop(img2D);
        boolean bottomLoop = hasBottomLoop(img2D);
        double symmetry = calculateSymmetry(img2D);

        return new ShapeFeatures(
                predictedDigit, confidence, holes, hLines, vLines,
                curves, topLoop, bottomLoop, symmetry
        );
    }

    /**
     * Compte le nombre de "trous" (régions blanches entourées de noir)
     */
    private static int countHoles(INDArray image) {
        int holes = 0;

        for (int y = 5; y < 23; y++) {
            boolean inWhite = false;
            int whiteCount = 0;

            for (int x = 0; x < 28; x++) {
                double pixel = image.getDouble(y, x);

                if (pixel > 0.5) { // Pixel blanc/actif
                    if (!inWhite) {
                        whiteCount++;
                        inWhite = true;
                    }
                } else {
                    inWhite = false;
                }
            }

            // Si on traverse plusieurs régions blanches, il y a probablement un trou
            if (whiteCount >= 2) {
                holes = Math.max(holes, whiteCount - 1);
            }
        }

        return Math.min(holes, 2); // Maximum 2 trous (comme le '8')
    }

    /**
     * Détecte les lignes horizontales dominantes
     */
    private static int countHorizontalLines(INDArray image) {
        int count = 0;

        // Vérifier le haut (y=3-8)
        if (hasStrongHorizontalLine(image, 3, 8)) count++;

        // Vérifier le milieu (y=11-16)
        if (hasStrongHorizontalLine(image, 11, 16)) count++;

        // Vérifier le bas (y=20-25)
        if (hasStrongHorizontalLine(image, 20, 25)) count++;

        return count;
    }

    private static boolean hasStrongHorizontalLine(INDArray image, int yStart, int yEnd) {
        for (int y = yStart; y < yEnd; y++) {
            int activePixels = 0;
            for (int x = 5; x < 23; x++) {
                if (image.getDouble(y, x) > 0.5) activePixels++;
            }
            if (activePixels > 12) return true; // Au moins 12 pixels actifs
        }
        return false;
    }

    /**
     * Détecte les lignes verticales dominantes
     */
    private static int countVerticalLines(INDArray image) {
        int count = 0;

        // Vérifier gauche (x=3-8)
        if (hasStrongVerticalLine(image, 3, 8)) count++;

        // Vérifier centre (x=11-16)
        if (hasStrongVerticalLine(image, 11, 16)) count++;

        // Vérifier droite (x=20-25)
        if (hasStrongVerticalLine(image, 20, 25)) count++;

        return count;
    }

    private static boolean hasStrongVerticalLine(INDArray image, int xStart, int xEnd) {
        for (int x = xStart; x < xEnd; x++) {
            int activePixels = 0;
            for (int y = 5; y < 23; y++) {
                if (image.getDouble(y, x) > 0.5) activePixels++;
            }
            if (activePixels > 12) return true;
        }
        return false;
    }

    /**
     * Estime le nombre de courbes
     */
    private static int countCurves(INDArray image) {
        int curves = 0;

        // Scan des quadrants pour détecter les courbes
        if (hasCurveInRegion(image, 0, 14, 0, 14)) curves++;   // Haut-gauche
        if (hasCurveInRegion(image, 0, 14, 14, 28)) curves++;  // Haut-droite
        if (hasCurveInRegion(image, 14, 28, 0, 14)) curves++; // Bas-gauche
        if (hasCurveInRegion(image, 14, 28, 14, 28)) curves++; // Bas-droite

        return Math.min(curves, 4);
    }

    private static boolean hasCurveInRegion(INDArray image, int yStart, int yEnd, int xStart, int xEnd) {
        int activePixels = 0;
        for (int y = yStart; y < yEnd; y++) {
            for (int x = xStart; x < xEnd; x++) {
                if (image.getDouble(y, x) > 0.5) activePixels++;
            }
        }
        return activePixels > 20;
    }

    /**
     * Vérifie s'il y a une boucle en haut (analyse la moitié supérieure)
     */
    private static boolean hasTopLoop(INDArray image) {
        // Extraire la partie supérieure (lignes 0-13)
        INDArray topHalf = image.get(
                NDArrayIndex.interval(0, 14),
                NDArrayIndex.all()
        );
        return countHoles(topHalf) > 0;
    }

    /**
     * Vérifie s'il y a une boucle en bas (analyse la moitié inférieure)
     */
    private static boolean hasBottomLoop(INDArray image) {
        // Extraire la partie inférieure (lignes 14-27)
        INDArray bottomHalf = image.get(
                NDArrayIndex.interval(14, 28),
                NDArrayIndex.all()
        );
        return countHoles(bottomHalf) > 0;
    }

    /**
     * Calcule le score de symétrie verticale
     */
    private static double calculateSymmetry(INDArray image) {
        double symmetryScore = 0;
        int comparisons = 0;

        for (int y = 0; y < 28; y++) {
            for (int x = 0; x < 14; x++) {
                double left = image.getDouble(y, x);
                double right = image.getDouble(y, 27 - x);
                symmetryScore += 1.0 - Math.abs(left - right);
                comparisons++;
            }
        }

        return symmetryScore / comparisons;
    }
}