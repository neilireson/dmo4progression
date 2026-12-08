#!/bin/bash

# Given a experiment configuration with the random seed 42, create duplicates with different seeds

for i in {52..61}; do for j in {0..3}; do sed "s/42/${i}/g" 42_G$j.json > ${i}_G$j.json; done; done