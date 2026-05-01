#ifndef __Stonefish__MySimulationManager__
#define __Stonefish__MySimulationManager__


#include <core/SimulationManager.h>

#define PARSED_SCENARIO

class MySimulationManager : public sf::SimulationManager
{
public:
    MySimulationManager(sf::Scalar stepsPerSecond);
    void BuildScenario();
};


#endif
