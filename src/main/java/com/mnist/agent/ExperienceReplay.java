package com.mnist.agent;

import com.mnist.environment.State;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

public class ExperienceReplay {
    private final List<Experience> memory;
    private final int capacity;
    private final Random random;

    public ExperienceReplay(int capacity) {
        this.capacity = capacity;
        this.memory = new ArrayList<>();
        this.random = new Random(42);
    }

    public void store(State state, int action, double reward, State nextState, boolean done) {
        Experience exp = new Experience(
                state.flatten(),
                action,
                reward,
                nextState.flatten(),
                done
        );

        if (memory.size() >= capacity) {
            memory.remove(0);
        }
        memory.add(exp);
    }

    public List<Experience> sample(int batchSize) {
        List<Experience> batch = new ArrayList<>();
        int size = Math.min(batchSize, memory.size());

        for (int i = 0; i < size; i++) {
            batch.add(memory.get(random.nextInt(memory.size())));
        }

        return batch;
    }

    public int size() {
        return memory.size();
    }

    public record Experience(INDArray state, int action, double reward,
                             INDArray nextState, boolean done) {}
}