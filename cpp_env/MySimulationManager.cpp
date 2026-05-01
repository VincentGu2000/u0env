
#include "MySimulationManager.h"

#include <core/ScenarioParser.h>
#include <utils/SystemUtil.hpp>

#include <entities/statics/Plane.h>
#include <entities/solids/Sphere.h>

MySimulationManager::MySimulationManager(sf::Scalar stepsPerSecond) : SimulationManager(stepsPerSecond)
{
}

void MySimulationManager::BuildScenario()
{
#ifdef PARSED_SCENARIO
    sf::ScenarioParser parser(this);
    bool success = parser.Parse(sf::GetDataPath() + "../scenarios/my_simulation_test.scn");
    if(!success)
        cCritical("Scenario parser: Parsing failed!");
#else
    // Define physical materials
    CreateMaterial("Aluminium", 2700.0, 0.8);  // Aluminium, density 2700kg/m³, damping 0.8
    CreateMaterial("Steel", 7810.0, 0.9);      // Steel, density 7810kg/m³, damping 0.9

    // Set material interaction parameters (friction coefficient, restitution coefficient)
    SetMaterialsInteraction("Aluminium", "Aluminium", 0.7, 0.5);
    SetMaterialsInteraction("Steel", "Steel", 0.4, 0.2);
    SetMaterialsInteraction("Aluminium", "Steel", 0.6, 0.4);

    // Create graphical looks (appearance)
    CreateLook("gray", sf::Color::Gray(0.5f), 0.3f, 0.2f); // Neutral gray
    CreateLook("red", sf::Color::RGB(1.f,0.f,0.f), 0.1f, 0.f); // Red

    // Add a static ground plane
    sf::Plane* plane = new sf::Plane("Ground", 10000.0, "Steel", "gray");
    AddStaticEntity(plane, sf::I4()); // sf::I4() is the identity transform matrix

    // Add an aluminium sphere at Z = -1.0
    sf::BodyPhysicsSettings settings;
    settings.mode = sf::BodyPhysicsMode::SURFACE;
    sf::Sphere* sph = new sf::Sphere("Sphere", settings, 0.1, sf::I4(), "Aluminium", "red");
    AddSolidEntity(sph, sf::Transform(sf::IQ(), sf::Vector3(0.0,0.0,-1.0)));

#endif
}
