#include "physics.hh"
#include "G4GenericIon.hh"
#include "G4EmParameters.hh"

PhysicsList::PhysicsList(){
    

    //RegisterPhysics(new G4EmStandardPhysics()); 
    RegisterPhysics(new G4EmLivermorePhysics()); // added 03/12/26

    G4NuclearLevelData::GetInstance()->AddPrivateData(12, 26, "../data/z12.a26.s2223"); // user-defined Photoevaporation file for compound of interest

    G4DeexPrecoParameters *deex = G4NuclearLevelData::GetInstance()->GetParameters();
    deex->SetCorrelatedGamma(true); // Enables angular correlation for gamma cascades

    G4EmParameters::Instance()->SetFluo(true);
    G4EmParameters::Instance()->SetAuger(true);
    //G4EmParameters::Instance()->SetPixe(true);

    RegisterPhysics(new G4IonPhysics());
    RegisterPhysics(new G4OpticalPhysics());
    RegisterPhysics(new G4DecayPhysics());
    RegisterPhysics(new G4RadioactiveDecayPhysics());
    G4EmParameters::Instance()->SetBuildCSDARange(true);

}

PhysicsList::~PhysicsList(){}

void PhysicsList::ConstructParticle()
{
    G4VModularPhysicsList::ConstructParticle();
    G4GenericIon::GenericIonDefinition();
}